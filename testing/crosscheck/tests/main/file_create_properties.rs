#![cfg(feature = "__libhdf5-1.10")]

use std::path::Path;

use hdf5_pure::CreationOrder;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::LengthWidth;
use hdf5_pure::LinkPhaseChange;
use hdf5_pure::OffsetWidth;
use hdf5_pure::UserblockSize;
use libhdf5::file::LibraryVersion;
use libhdf5::plist::file_create::FileSpaceStrategy as NativeStrategy;
use libhdf5::plist::file_create::Sizeof;
use libhdf5::plist::file_create::SizeofInfo;
use libhdf5::plist::group_create::LinkCreationOrder as NativeCreationOrder;
use libhdf5::plist::group_create::LinkPhaseChange as NativeLinkPhaseChange;
use rstest::rstest;
use test_util_hdf5::native::file as native_file;

#[rstest]
#[case::default_untracked(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    0,
    None,
    LinkPhaseChange::default(),
    CreationOrder::Untracked
)]
#[case::widths_and_userblock(
    OffsetWidth::Four,
    LengthWidth::Two,
    512,
    None,
    LinkPhaseChange::from_constants::<12, 4>(),
    CreationOrder::Tracked
)]
#[case::fsm_aggr_indexed(
    OffsetWidth::Eight,
    LengthWidth::Four,
    4096,
    Some(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(16)
            .with_page_size(FileSpacePageSize::try_from(8192).unwrap())
            .build()
    ),
    LinkPhaseChange::from_constants::<10, 0>(),
    CreationOrder::Indexed
)]
#[case::page_always_dense(
    OffsetWidth::Four,
    LengthWidth::Eight,
    4096,
    Some(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(32)
            .with_page_size(FileSpacePageSize::DEFAULT)
            .build()
    ),
    LinkPhaseChange::AlwaysDense,
    CreationOrder::Indexed
)]
#[case::none_strategy(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    0,
    Some(FileSpaceSettings::none()),
    LinkPhaseChange::from_constants::<4, 2>(),
    CreationOrder::Tracked
)]
#[case::aggr_strategy(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    512,
    Some(FileSpaceSettings::aggr()),
    LinkPhaseChange::default(),
    CreationOrder::Untracked
)]
fn file_builder_and_file_create_properties_match_libhdf5(
    #[case] offset_width: OffsetWidth,
    #[case] length_width: LengthWidth,
    #[case] userblock: u64,
    #[case] file_space_settings: Option<FileSpaceSettings>,
    #[case] phase_change: LinkPhaseChange,
    #[case] creation_order: CreationOrder,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("written_by_pure.h5");

    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(offset_width)
        .with_length_width(length_width)
        .with_userblock(UserblockSize::try_from(userblock).unwrap())
        .with_root_group_link_phase_change(phase_change)
        .with_root_group_link_creation_order(creation_order);
    if let Some(settings) = file_space_settings {
        builder.with_file_space_settings(settings);
    }
    builder.create_dataset("second").with_data::<i32>(&[2]);
    builder.create_dataset("first").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();

    let file = File::open(&path).unwrap();
    let properties = file.create_properties().unwrap();
    file.close().unwrap();

    let mut expected = FileCreateProperties::new()
        .with_offset_width(offset_width)
        .with_length_width(length_width)
        .with_userblock(UserblockSize::try_from(userblock).unwrap())
        .with_root_group_link_phase_change(phase_change)
        .with_root_group_link_creation_order(creation_order);
    if let Some(settings) = file_space_settings {
        expected = expected.with_file_space_settings(settings);
    }
    assert_eq!(properties, expected);
    assert_properties_match_libhdf5(&path, properties);
    dir.close().unwrap();
}

#[rstest]
#[case::v110_fsm_aggr(
    LibraryVersion::V110,
    OffsetWidth::Four,
    LengthWidth::Two,
    512,
    Some(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(16)
            .with_page_size(FileSpacePageSize::try_from(8192).unwrap())
            .build()
    ),
    LinkPhaseChange::from_constants::<12, 4>(),
    CreationOrder::Indexed
)]
#[case::v110_page_always_dense(
    LibraryVersion::V110,
    OffsetWidth::Four,
    LengthWidth::Eight,
    4096,
    Some(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(8)
            .with_page_size(FileSpacePageSize::DEFAULT)
            .build()
    ),
    LinkPhaseChange::AlwaysDense,
    CreationOrder::Tracked
)]
#[case::v110_none(
    LibraryVersion::V110,
    OffsetWidth::Eight,
    LengthWidth::Eight,
    0,
    Some(FileSpaceSettings::none()),
    LinkPhaseChange::default(),
    CreationOrder::Untracked
)]
#[case::v110_aggr(
    LibraryVersion::V110,
    OffsetWidth::Eight,
    LengthWidth::Four,
    0,
    Some(FileSpaceSettings::aggr()),
    LinkPhaseChange::from_constants::<6, 0>(),
    CreationOrder::Indexed
)]
#[case::earliest_v0(
    LibraryVersion::Earliest,
    OffsetWidth::Four,
    LengthWidth::Four,
    512,
    None,
    LinkPhaseChange::default(),
    CreationOrder::Untracked
)]
fn file_create_properties_reads_and_round_trips_libhdf5_files(
    #[case] low_version: LibraryVersion,
    #[case] offset_width: OffsetWidth,
    #[case] length_width: LengthWidth,
    #[case] userblock: u64,
    #[case] file_space_settings: Option<FileSpaceSettings>,
    #[case] phase_change: LinkPhaseChange,
    #[case] creation_order: CreationOrder,
) {
    let dir = tempfile::tempdir().unwrap();
    let native_path = dir.path().join("native.h5");

    let mut native_builder = libhdf5::File::with_options();
    native_builder
        .with_fapl(|fapl| fapl.libver_bounds(low_version, LibraryVersion::latest()))
        .with_fcpl(|fcpl| {
            let fcpl = fcpl
                .sizes(SizeofInfo {
                    sizeof_addr: native_offset_width(offset_width),
                    sizeof_size: native_length_width(length_width),
                })
                .userblock(userblock)
                .link_creation_order(native_creation_order(creation_order));
            if let Some(settings) = file_space_settings {
                fcpl.file_space_strategy(native_file_space_strategy(settings))
                    .file_space_page_size(settings.page_size().get())
            } else {
                fcpl
            }
        });
    let native = native_file::create_with_root_link_phase_change(
        &native_path,
        &mut native_builder,
        (
            u32::from(phase_change.max_compact()),
            u32::from(phase_change.min_dense()),
        ),
    );
    native
        .new_dataset::<i32>()
        .shape([2])
        .create("values")
        .unwrap()
        .write(&[10, 20])
        .unwrap();
    native.close().unwrap();

    let file = File::open(&native_path).unwrap();
    let properties = file.create_properties().unwrap();
    file.close().unwrap();

    let mut expected = FileCreateProperties::new()
        .with_offset_width(offset_width)
        .with_length_width(length_width)
        .with_userblock(UserblockSize::try_from(userblock).unwrap())
        .with_root_group_link_phase_change(phase_change)
        .with_root_group_link_creation_order(creation_order);
    if let Some(settings) = file_space_settings {
        expected = expected.with_file_space_settings(settings);
    }
    assert_eq!(properties, expected);
    assert_properties_match_libhdf5(&native_path, properties);

    let round_trip_path = dir.path().join("round_tripped.h5");
    let mut rebuilt = FileBuilder::new();
    rebuilt.with_create_properties(properties);
    rebuilt.create_dataset("values").with_data::<i32>(&[10, 20]);
    rebuilt.write(&round_trip_path).unwrap();

    let reopened = File::open(&round_trip_path).unwrap();
    let round_tripped = reopened.create_properties().unwrap();
    reopened.close().unwrap();

    assert_eq!(round_tripped, properties);
    assert_properties_match_libhdf5(&round_trip_path, round_tripped);
    dir.close().unwrap();
}

#[rstest]
#[case::plain(0, 0)]
#[case::userblock(512, 512)]
#[case::jammed(0, 512)]
#[case::unjammed(512, 0)]
fn file_create_properties_relocated_userblock_matches_libhdf5(
    #[case] stored_base: usize,
    #[case] signature_offset: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let original_path = dir.path().join("original.h5");
    let relocated_path = dir.path().join("relocated.h5");

    let original = libhdf5::File::with_options()
        .with_fcpl(|fcpl| fcpl.userblock(stored_base as u64))
        .with_fapl(|fapl| fapl.libver_v110())
        .create(&original_path)
        .unwrap();
    original
        .new_dataset::<i32>()
        .shape([3])
        .create("values")
        .unwrap()
        .write(&[1, 2, 3])
        .unwrap();
    original.close().unwrap();

    let original_bytes = std::fs::read(&original_path).unwrap();
    let mut relocated_bytes = vec![0_u8; signature_offset];
    relocated_bytes.extend_from_slice(&original_bytes[stored_base..]);
    std::fs::write(&relocated_path, relocated_bytes).unwrap();

    let file = File::open(&relocated_path).unwrap();
    let properties = file.create_properties().unwrap();
    file.close().unwrap();

    assert_eq!(
        properties.userblock(),
        UserblockSize::try_from(signature_offset as u64).unwrap()
    );
    assert_properties_match_libhdf5(&relocated_path, properties);
    dir.close().unwrap();
}

fn assert_properties_match_libhdf5(path: &Path, properties: FileCreateProperties) {
    let native = native_file::libhdf5_open(path);
    let fcpl = native.create_plist().unwrap();
    assert_eq!(
        fcpl.get_sizes().unwrap(),
        SizeofInfo {
            sizeof_addr: native_offset_width(properties.offset_width()),
            sizeof_size: native_length_width(properties.length_width()),
        }
    );
    assert_eq!(fcpl.get_userblock().unwrap(), properties.userblock().get());

    let expected_space = properties.file_space_settings().unwrap_or_default();
    assert_eq!(
        fcpl.get_file_space_strategy().unwrap(),
        native_file_space_strategy(expected_space)
    );
    assert_eq!(
        fcpl.get_file_space_page_size().unwrap(),
        expected_space.page_size().get()
    );

    let root = native.group("/").unwrap();
    let gcpl = root.gcpl().unwrap();
    let expected_phase = properties.root_group_link_phase_change();
    assert_eq!(
        gcpl.get_link_phase_change().unwrap(),
        NativeLinkPhaseChange {
            max_compact: u32::from(expected_phase.max_compact()),
            min_dense: u32::from(expected_phase.min_dense()),
        }
    );
    assert_eq!(
        gcpl.get_link_creation_order().unwrap(),
        native_creation_order(properties.root_group_link_creation_order())
    );
    drop(root);
    native.close().unwrap();
}

fn native_offset_width(width: OffsetWidth) -> Sizeof {
    match width {
        OffsetWidth::Two => Sizeof::Bytes2,
        OffsetWidth::Four => Sizeof::Bytes4,
        OffsetWidth::Eight => Sizeof::Bytes8,
    }
}

fn native_length_width(width: LengthWidth) -> Sizeof {
    match width {
        LengthWidth::Two => Sizeof::Bytes2,
        LengthWidth::Four => Sizeof::Bytes4,
        LengthWidth::Eight => Sizeof::Bytes8,
    }
}

fn native_file_space_strategy(settings: FileSpaceSettings) -> NativeStrategy {
    match settings.strategy() {
        FileSpaceStrategy::None => NativeStrategy::None,
        FileSpaceStrategy::Aggr => NativeStrategy::PageAggregation,
        FileSpaceStrategy::FsmAggr => NativeStrategy::FreeSpaceManager {
            paged: false,
            persist: settings.persist(),
            threshold: settings.threshold(),
        },
        FileSpaceStrategy::Page => NativeStrategy::FreeSpaceManager {
            paged: true,
            persist: settings.persist(),
            threshold: settings.threshold(),
        },
    }
}

fn native_creation_order(order: CreationOrder) -> NativeCreationOrder {
    match order {
        CreationOrder::Untracked => NativeCreationOrder::Untracked,
        CreationOrder::Tracked => NativeCreationOrder::Tracked,
        CreationOrder::Indexed => NativeCreationOrder::Indexed,
    }
}

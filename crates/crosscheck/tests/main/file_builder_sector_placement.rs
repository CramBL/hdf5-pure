#![cfg(feature = "__libhdf5-1.10")]

use std::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::{
    AttrValue, CharacterSet, Datatype, File, FileAccessProperties, FileBuilder, FileSpacePageSize,
    FileSpaceSettings, FileSpaceStrategy, LibVer, PersistedFreeSpacePolicy, RepackOptions,
    StringPadding, StringType, UserblockSize,
};
use rstest::rstest;
use test_util_hdf5::file_space_oracle;

use crate::test_util::c_object;

#[rstest]
#[case::none_zero_base(FileSpaceSettings::none(), 0)]
#[case::aggr_zero_base(FileSpaceSettings::aggr(), 0)]
#[case::fsm_nonpersistent(FileSpaceSettings::fsm_aggr().with_persistence(false).build(), 0)]
#[case::fsm_persistent_t1(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(), 0)]
#[case::fsm_persistent_t128(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(128).build(), 0)]
#[case::fsm_persistent_userblock_4096(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(), 4_096)]
#[case::page_nonpersistent_4096(FileSpaceSettings::page().with_persistence(false).build(), 0)]
#[case::page_persistent_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    0
)]
#[case::page_persistent_4096_t1(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(1)
        .build(),
    0
)]
#[case::page_persistent_4096_t128(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(128)
        .build(),
    4_096
)]
fn libhdf5_agrees_on_free_space_maps_for_sector_placed_file_builder_files(
    #[case] settings: FileSpaceSettings,
    #[case] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("builder_oracle.h5");
    write_sector_spanning_fixture(&path, settings, userblock);

    let case = format!("builder/{settings:?}/base={userblock}");
    file_space_oracle::observe(&path, &case, "created");

    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new()
                .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict),
        )
        .unwrap();
        file.root()
            .set_attr("root_note", AttrValue::String("r".repeat(180)))
            .unwrap();
        file.group("empty_group")
            .unwrap()
            .set_attr("grp_note", AttrValue::String("g".repeat(180)))
            .unwrap();
        file.dataset("ds03")
            .unwrap()
            .set_attr("ds_note", AttrValue::String("d".repeat(180)))
            .unwrap();
        file.root().delete("ds07").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }
    file_space_oracle::observe(&path, &case, "after-rust-edit");

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(
            native.dataset("ds00").unwrap().read_raw::<i32>().unwrap(),
            vec![0; 16]
        );
        assert_eq!(
            native
                .dataset("nested/typed_ds")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![10, 20, 30, 40]
        );
        native
            .new_dataset::<i32>()
            .shape([32])
            .create("from_c")
            .unwrap()
            .write_raw(&vec![99; 32])
            .unwrap();
        native.close().unwrap();
    }
    file_space_oracle::observe(&path, &case, "after-c-edit");

    let reader = File::open(&path).unwrap();
    assert_eq!(
        reader.dataset("from_c").unwrap().read::<i32>().unwrap(),
        vec![99; 32]
    );
    assert_eq!(
        reader.dataset("ds03").unwrap().attrs().unwrap()["ds_note"],
        AttrValue::String("d".repeat(180))
    );
    reader.close().unwrap();
}

#[rstest]
#[case::none(FileSpaceSettings::none())]
#[case::aggr(FileSpaceSettings::aggr())]
#[case::fsm_persistent(FileSpaceSettings::fsm_aggr().with_persistence(true).build())]
#[case::page_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build()
)]
#[case::page_4096(FileSpaceSettings::page().with_persistence(true).build())]
fn libhdf5_agrees_on_free_space_maps_for_sector_placed_repacked_files(
    #[case] settings: FileSpaceSettings,
) {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.h5");
    let output = dir.path().join("repacked.h5");
    write_sector_spanning_fixture(&source, FileSpaceSettings::none(), 0);

    hdf5_pure::repack(
        &source,
        &output,
        &RepackOptions::new().with_file_space_settings(settings),
    )
    .unwrap();

    let case = format!("repack/{settings:?}");
    file_space_oracle::observe(&output, &case, "repacked");

    let native = libhdf5::File::open(&output).unwrap();
    for index in 0..10usize {
        assert_eq!(
            native
                .dataset(&format!("ds{index:02}"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![i32::try_from(index).unwrap(); 16]
        );
    }
    assert_eq!(
        native
            .dataset("nested/typed_ds")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        vec![10, 20, 30, 40]
    );
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_and_edits_continuation_padded_committed_datatypes_from_file_builder_and_repack() {
    let dir = tempfile::tempdir().unwrap();
    let initial = dir.path().join("committed.h5");
    let repacked = dir.path().join("committed_repacked.h5");
    write_sector_spanning_fixture(
        &initial,
        FileSpaceSettings::fsm_aggr().with_persistence(true).build(),
        0,
    );
    hdf5_pure::repack(
        &initial,
        &repacked,
        &RepackOptions::new()
            .with_file_space_settings(FileSpaceSettings::page().with_persistence(true).build()),
    )
    .unwrap();

    for path in [&initial, &repacked] {
        let native = libhdf5::File::open_rw(path).unwrap();
        for (name, expected_size) in [
            ("tiny_u8", 1usize),
            ("tiny_i32", 4usize),
            ("tiny_str", 4usize),
            ("shared_i32", 4usize),
        ] {
            let token = native.loc_info_by_name(name).unwrap().token;
            let object = native.open_by_token(token).unwrap();
            let dtype = object.as_datatype().unwrap();
            assert!(dtype.is_committed(), "{name}");
            assert_eq!(dtype.size(), expected_size, "{name}");
            dtype
                .as_location()
                .unwrap()
                .new_attr::<i32>()
                .create("c_tag")
                .unwrap()
                .write_scalar(&7_i32)
                .unwrap();
        }
        native.close().unwrap();

        let pure = File::open(path).unwrap();
        assert_eq!(
            pure.dataset("nested/typed_ds")
                .unwrap()
                .read::<i32>()
                .unwrap(),
            vec![10, 20, 30, 40]
        );
        pure.close().unwrap();
    }
}

#[test]
fn libhdf5_agrees_on_whole_skipped_page_sections_for_non_512_page_size() {
    const PAGE: u64 = 600;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page_600_whole_skip_oracle.h5");
    let settings = FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(1)
        .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap())
        .build();
    let mut builder = FileBuilder::new();
    builder
        .with_libver_bounds(LibVer::V110, LibVer::V114)
        .with_file_space_settings(settings);
    builder
        .create_dataset("large_prefix")
        .with_data::<i32>(&[1, 2, 3, 4])
        .set_attr("pad", AttrValue::String("a".repeat(1_250)));
    builder
        .create_dataset("skipped_target")
        .with_data::<i32>(&[5, 6, 7, 8])
        .set_attr("pad", AttrValue::String("b".repeat(380)));
    builder.write(&path).unwrap();

    let case = "builder/page=600/whole-page-sector-skip";
    file_space_oracle::observe(&path, case, "created");

    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new()
                .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict),
        )
        .unwrap();
        file.dataset("skipped_target")
            .unwrap()
            .set_attr("extra", AttrValue::String("c".repeat(120)))
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }
    file_space_oracle::observe(&path, case, "after-rust-edit");

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        assert_eq!(c_object::header_address(&native, "skipped_target"), 3_072);
        assert_eq!(
            native
                .dataset("skipped_target")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![5, 6, 7, 8]
        );
        native
            .new_dataset::<i32>()
            .shape([16])
            .create("from_c")
            .unwrap()
            .write_raw(&vec![11; 16])
            .unwrap();
        native.close().unwrap();
    }
    file_space_oracle::observe(&path, case, "after-c-edit");
}

fn write_sector_spanning_fixture(path: &Path, settings: FileSpaceSettings, userblock: u64) {
    let mut builder = FileBuilder::new();
    builder
        .with_libver_bounds(LibVer::V110, LibVer::V114)
        .with_file_space_settings(settings);
    if userblock != 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    }

    builder.commit_datatype("tiny_u8", Datatype::u8());
    builder.commit_datatype("tiny_i32", Datatype::i32());
    builder.commit_datatype(
        "tiny_str",
        Datatype::String(StringType::new(
            NonZeroU32::new(4).unwrap(),
            StringPadding::NullTerminate,
            CharacterSet::Ascii,
        )),
    );
    builder.commit_datatype("shared_i32", Datatype::i32());

    let empty = builder.create_group("empty_group").finish();
    builder.add_group(empty);

    let mut nested = builder.create_group("nested");
    nested
        .create_dataset("typed_ds")
        .with_data::<i32>(&[10, 20, 30, 40])
        .with_committed_datatype("/shared_i32");
    let nested = nested.finish();
    builder.add_group(nested);

    for index in 0..10usize {
        let ds = builder.create_dataset(&format!("ds{index:02}"));
        ds.with_data::<i32>(&[i32::try_from(index).unwrap(); 16]);
        if index % 3 == 0 {
            ds.with_chunks(&[8]);
        }
    }

    if settings.strategy() != FileSpaceStrategy::Page || settings.page_size().get() >= 4_096 {
        builder
            .create_dataset("wide_header")
            .with_data::<i32>(&[1, 2])
            .set_attr("pad", AttrValue::String("p".repeat(520)));
    }

    builder.write(path).unwrap();
}

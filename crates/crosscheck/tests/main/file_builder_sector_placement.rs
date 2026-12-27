#![cfg(feature = "__libhdf5-1.10")]

use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::{
    AttrValue, CharacterSet, Datatype, File, FileAccessProperties, FileBuilder, FileSpacePageSize,
    FileSpaceSettings, FileSpaceStrategy, LibVer, MaxExtent, PersistedFreeSpacePolicy,
    RepackOptions, StringPadding, StringType, UserblockSize,
};
use rstest::rstest;
use test_util_hdf5::file_space_oracle;
use test_util_hdf5::session;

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

#[rstest]
#[case::none_compact(FileSpaceSettings::none(), 12)]
#[case::none_oversized(FileSpaceSettings::none(), 145)]
#[case::fsm_persistent_oversized(
    FileSpaceSettings::fsm_aggr()
        .with_persistence(true)
        .with_threshold(1)
        .build(),
    145
)]
#[case::page_512_oversized(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    145
)]
#[case::page_4096_oversized(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(1)
        .build(),
    650
)]
fn libhdf5_reads_and_updates_extensible_datasets_with_trailing_dataspace_and_nil_padding(
    #[case] settings: FileSpaceSettings,
    #[case] extra_attr_len: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let builder_path = dir.path().join("builder.h5");
    let repacked_path = dir.path().join("repacked.h5");
    let attr_payload = "p".repeat(extra_attr_len);

    let mut builder = FileBuilder::new();
    builder
        .with_libver_bounds(LibVer::V110, LibVer::V114)
        .with_file_space_settings(settings);
    let unlimited = builder.create_dataset("samples");
    unlimited
        .with_data::<i32>(&[0, 1, 2, 3])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    for idx in 0..6 {
        unlimited.set_attr(
            &format!("meta_{idx}"),
            AttrValue::String(format!("v{idx}_{attr_payload}")),
        );
    }
    let finite = builder.create_dataset("finite");
    finite
        .with_data::<i32>(&[10, 20, 30, 40])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::fixed(32).unwrap()]);
    for idx in 0..6 {
        finite.set_attr(
            &format!("meta_{idx}"),
            AttrValue::String(format!("f{idx}_{attr_payload}")),
        );
    }
    let single = builder.create_dataset("single_chunk");
    single
        .with_data::<i32>(&[20, 21, 22, 23])
        .with_chunks(&[16])
        .with_maxshape(&[MaxExtent::fixed(16).unwrap()]);
    for idx in 0..6 {
        single.set_attr(
            &format!("meta_{idx}"),
            AttrValue::String(format!("s{idx}_{attr_payload}")),
        );
    }
    for variant in 0..32usize {
        let padded = builder.create_dataset(&format!("padded_{variant}"));
        padded
            .with_data::<i32>(&[1, 2, 3, 4])
            .with_chunks(&[4])
            .with_maxshape(&[MaxExtent::unlimited()])
            .set_attr("pad", AttrValue::String("q".repeat(860 + variant * 16)));
    }
    builder.write(&builder_path).unwrap();

    file_space_oracle::observe(
        &builder_path,
        &format!("trailing-dataspace/{settings:?}/len={extra_attr_len}"),
        "created",
    );

    hdf5_pure::repack(
        &builder_path,
        &repacked_path,
        &RepackOptions::new().with_file_space_settings(settings),
    )
    .unwrap();
    file_space_oracle::observe(
        &repacked_path,
        &format!("trailing-dataspace-repack/{settings:?}/len={extra_attr_len}"),
        "repacked",
    );

    for path in [&builder_path, &repacked_path] {
        {
            let file = session::open_rw(path).unwrap();
            file.dataset("samples")
                .unwrap()
                .append(&[4i32, 5, 6, 7])
                .unwrap();
            file.dataset("finite")
                .unwrap()
                .append(&[50i32, 60, 70, 80])
                .unwrap();
            file.dataset("single_chunk")
                .unwrap()
                .append(&[24i32, 25, 26, 27])
                .unwrap();
            file.root()
                .create_dataset("committed", |ds| {
                    ds.with_data::<i32>(&[100, 101, 102, 103])
                        .with_chunks(&[4])
                        .with_maxshape(&[MaxExtent::unlimited()]);
                    for idx in 0..6 {
                        ds.set_attr(
                            &format!("meta_{idx}"),
                            AttrValue::String(format!("c{idx}_{attr_payload}")),
                        );
                    }
                })
                .unwrap();
            file.copy("samples", "copied").unwrap();
            file.commit().unwrap();
            file.dataset("committed")
                .unwrap()
                .append(&[104i32, 105, 106, 107])
                .unwrap();
            file.dataset("copied")
                .unwrap()
                .append(&[8i32, 9, 10, 11])
                .unwrap();
            file.close().unwrap();
        }

        file_space_oracle::observe(
            path,
            &format!("trailing-dataspace/{settings:?}/len={extra_attr_len}"),
            "after-rust-append-and-commit",
        );

        let native = libhdf5::File::open_rw(path).unwrap();
        assert_eq!(
            native
                .dataset("samples")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            native.dataset("finite").unwrap().read_raw::<i32>().unwrap(),
            vec![10, 20, 30, 40, 50, 60, 70, 80]
        );
        assert_eq!(
            native
                .dataset("single_chunk")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![20, 21, 22, 23, 24, 25, 26, 27]
        );
        assert_eq!(
            native
                .dataset("committed")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![100, 101, 102, 103, 104, 105, 106, 107]
        );
        assert_eq!(
            native.dataset("copied").unwrap().read_raw::<i32>().unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        );
        for variant in 0..32usize {
            assert_eq!(
                native
                    .dataset(&format!("padded_{variant}"))
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                vec![1, 2, 3, 4]
            );
        }
        native
            .dataset("samples")
            .unwrap()
            .new_attr::<i32>()
            .create("from_c")
            .unwrap()
            .write_scalar(&42)
            .unwrap();
        native.close().unwrap();

        let reopened = File::open(path).unwrap();
        assert_eq!(
            reopened.dataset("samples").unwrap().attrs().unwrap()["from_c"],
            AttrValue::I32(42)
        );
        assert_eq!(
            reopened.dataset("samples").unwrap().read::<i32>().unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );
        reopened.close().unwrap();
    }
}

use std::path::Path;

use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FileSpaceInfo;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::UserblockSize;
use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::__private::FileSpaceInfoVersion1Fields;
use hdf5_pure_format::__private::DEFAULT_THRESHOLD;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use rstest::rstest;

use test_util_hdf5::file_space;

#[rstest]
#[case::fsm_aggr(FileSpaceStrategy::FsmAggr, false, 0)]
#[case::persistent_fsm_aggr(FileSpaceStrategy::FsmAggr, true, 128)]
#[case::page(FileSpaceStrategy::Page, false, 0)]
#[case::persistent_page(FileSpaceStrategy::Page, true, 128)]
#[case::aggr(FileSpaceStrategy::Aggr, true, 128)]
#[case::none(FileSpaceStrategy::None, true, 128)]
fn recorded_settings_are_equivalent_for_rust_and_libhdf5_files(
    #[case] strategy: FileSpaceStrategy,
    #[case] persist: bool,
    #[case] threshold: u64,
    #[values(false, true)] c_origin: bool,
    #[values(false, true)] streaming: bool,
    #[values(false, true)] from_properties: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("recorded-settings.h5");
    let page_size = FileSpacePageSize::try_from(8192).unwrap();
    let expected = file_space::build_settings(strategy, |managed| {
        managed.with_persistence(persist).with_threshold(threshold)
    })
    .with_page_size(page_size);
    if c_origin {
        let c_strategy = match strategy {
            FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page => CStrategy::FreeSpaceManager {
                paged: strategy == FileSpaceStrategy::Page,
                persist,
                threshold,
            },
            FileSpaceStrategy::Aggr => CStrategy::PageAggregation,
            FileSpaceStrategy::None => CStrategy::None,
        };
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|properties| properties.libver_v110())
            .with_fcpl(|properties| {
                properties
                    .file_space_strategy(c_strategy)
                    .file_space_page_size(page_size.get())
                    .userblock(8192)
            })
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape(3)
            .create("data")
            .unwrap()
            .write(&[1, 2, 3])
            .unwrap();
        file.close().unwrap();
    } else {
        let mut builder = FileBuilder::new();
        if from_properties {
            builder.with_create_properties(
                FileCreateProperties::new().with_file_space_settings(expected),
            );
        } else {
            builder.with_file_space_settings(expected);
        }
        builder.with_userblock(UserblockSize::try_from(8192).unwrap());
        builder.create_dataset("data").with_data::<i32>(&[1, 2, 3]);
        builder.write(&path).unwrap();
        let file = libhdf5::File::open(&path).unwrap();
        let properties = file.create_plist().unwrap();
        let c_strategy = match strategy {
            FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page => CStrategy::FreeSpaceManager {
                paged: strategy == FileSpaceStrategy::Page,
                persist: expected.persist(),
                threshold: expected.threshold(),
            },
            FileSpaceStrategy::Aggr => CStrategy::PageAggregation,
            FileSpaceStrategy::None => CStrategy::None,
        };
        assert_eq!(properties.get_file_space_strategy().unwrap(), c_strategy);
        assert_eq!(
            properties.get_file_space_page_size().unwrap(),
            page_size.get()
        );
        assert_eq!(
            file.dataset("data").unwrap().read_raw::<i32>().unwrap(),
            [1, 2, 3]
        );
        file.close().unwrap();
    }
    let file = if streaming {
        File::open(&path).unwrap()
    } else {
        File::from_bytes(std::fs::read(&path).unwrap()).unwrap()
    };
    assert_eq!(file.file_space_settings().unwrap(), Some(expected));
    let info = file.file_space_info().unwrap().unwrap();
    assert_eq!(
        (
            info.strategy(),
            info.persist(),
            info.threshold(),
            info.page_size()
        ),
        (
            expected.strategy(),
            expected.persist(),
            expected.threshold(),
            Some(expected.page_size())
        )
    );
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
}

#[test]
fn c_library_reads_our_strategy() {
    let dir = tempfile::tempdir().unwrap();
    for (i, (ours, expected)) in [
        (
            FileSpaceStrategy::FsmAggr,
            CStrategy::FreeSpaceManager {
                paged: false,
                persist: false,
                threshold: 1,
            },
        ),
        (
            FileSpaceStrategy::Page,
            CStrategy::FreeSpaceManager {
                paged: true,
                persist: false,
                threshold: 1,
            },
        ),
        // libhdf5 maps the AGGR strategy onto its `PageAggregation` name.
        (FileSpaceStrategy::Aggr, CStrategy::PageAggregation),
        (FileSpaceStrategy::None, CStrategy::None),
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.path().join(format!("ours_{i}.h5"));
        let mut b = FileBuilder::new();
        b.create_dataset("d").with_data::<i32>(&[10, 20, 30]);
        b.with_file_space_settings(
            file_space::build_settings(ours, |managed| managed)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
        b.write(&path).unwrap();

        // libhdf5 opens our file, reads the data, and recovers the strategy
        // from the superblock-extension File Space Info message.
        let f = libhdf5::File::open(&path).unwrap();
        assert_eq!(
            f.dataset("d").unwrap().read_raw::<i32>().unwrap(),
            vec![10, 20, 30]
        );
        let strategy = f.create_plist().unwrap().get_file_space_strategy().unwrap();
        assert_eq!(
            strategy, expected,
            "strategy {ours:?} read back by the C library"
        );
    }
}

#[rstest]
#[case::fsm_aggr_at_the_minimum(FileSpaceStrategy::FsmAggr, FileSpacePageSize::MIN)]
#[case::fsm_aggr_at_the_maximum(FileSpaceStrategy::FsmAggr, FileSpacePageSize::MAX)]
#[case::fsm_aggr_at_an_irregular_size(FileSpaceStrategy::FsmAggr, FileSpacePageSize::try_from(3000).unwrap())]
#[case::page_at_an_irregular_size(FileSpaceStrategy::Page, FileSpacePageSize::try_from(3000).unwrap())]
#[case::page_at_the_minimum(FileSpaceStrategy::Page, FileSpacePageSize::MIN)]
#[case::aggr_at_the_maximum(FileSpaceStrategy::Aggr, FileSpacePageSize::MAX)]
#[case::none_at_the_maximum(FileSpaceStrategy::None, FileSpacePageSize::MAX)]
fn libhdf5_reads_the_requested_page_size(
    #[case] strategy: FileSpaceStrategy,
    #[case] page_size: FileSpacePageSize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bound.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<i32>(&[10, 20, 30]);
    b.with_file_space_settings(
        file_space::build_settings(strategy, |managed| managed).with_page_size(page_size),
    );
    b.write(&path).unwrap();

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        (
            f.dataset("d").unwrap().read_raw::<i32>().unwrap(),
            f.create_plist()
                .unwrap()
                .get_file_space_page_size()
                .unwrap(),
        ),
        (vec![10, 20, 30], page_size.get())
    );
}

#[rstest]
#[case::fsm_aggr_at_the_minimum(false, FileSpacePageSize::MIN)]
#[case::fsm_aggr_at_the_maximum(false, FileSpacePageSize::MAX)]
#[case::fsm_aggr_at_an_irregular_size(false, FileSpacePageSize::try_from(3000).unwrap())]
#[case::page_at_an_irregular_size(true, FileSpacePageSize::try_from(3000).unwrap())]
#[case::page_at_the_minimum(true, FileSpacePageSize::MIN)]
fn reads_the_page_size_libhdf5_writes(#[case] paged: bool, #[case] page_size: FileSpacePageSize) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bound.h5");
    libhdf5::FileBuilder::new()
        .with_fapl(|fapl| fapl.libver_v110())
        .with_fcpl(|fcpl| {
            fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                paged,
                persist: false,
                threshold: 1,
            })
            .file_space_page_size(page_size.get())
        })
        .create(&path)
        .unwrap()
        .close()
        .unwrap();

    assert_eq!(
        File::open(&path)
            .unwrap()
            .file_space_info()
            .unwrap()
            .map(|info| info.page_size()),
        Some(Some(page_size))
    );
}

#[test]
fn we_read_c_library_strategy() {
    let dir = tempfile::tempdir().unwrap();

    // Each case: a C-written strategy and what hdf5-pure should report. The C
    // library only writes a File Space Info message for non-default settings, so
    // these all differ from the default (FSM_AGGR, non-persistent).
    let write_c = |path: &Path, strategy: CStrategy| {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(move |fcpl| fcpl.file_space_strategy(strategy))
            .create(path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((3,))
            .create("d")
            .unwrap()
            .write(&[1i32, 2, 3])
            .unwrap();
        file.close().unwrap();
    };

    // NONE and AGGR: non-persistent, no manager addresses.
    let p_none = dir.path().join("c_none.h5");
    write_c(&p_none, CStrategy::None);
    let f = File::open(&p_none).unwrap();
    assert_eq!(
        f.file_space_info().unwrap(),
        Some(unmanaged_file_space_info(FileSpaceStrategy::None))
    );
    assert_eq!(
        f.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );

    let p_aggr = dir.path().join("c_aggr.h5");
    write_c(&p_aggr, CStrategy::PageAggregation);
    assert_eq!(
        File::open(&p_aggr).unwrap().file_space_info().unwrap(),
        Some(unmanaged_file_space_info(FileSpaceStrategy::Aggr))
    );

    // FSM_AGGR with persist=true: the message carries free-space-manager
    // addresses, which we parse (without following them to their on-disk blocks).
    let p_persist = dir.path().join("c_persist.h5");
    write_c(
        &p_persist,
        CStrategy::FreeSpaceManager {
            paged: false,
            persist: true,
            threshold: 5,
        },
    );
    let f = File::open(&p_persist).unwrap();
    let info = f
        .file_space_info()
        .unwrap()
        .expect("persisted file records a strategy");
    assert_eq!(info.strategy(), FileSpaceStrategy::FsmAggr);
    assert!(info.persist(), "persist flag is read");
    assert_eq!(info.threshold(), 5);
    assert!(
        !info.manager_addrs().is_empty(),
        "a persisted file carries free-space-manager addresses"
    );
    // The data still reads correctly.
    assert_eq!(
        f.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

/// The settings of a file whose `strategy` has no free-space managers: no persistence, the default
/// threshold and page size, and no manager addresses.
fn unmanaged_file_space_info(strategy: FileSpaceStrategy) -> FileSpaceInfo {
    FileSpaceInfoFields {
        strategy,
        persist: false,
        threshold: DEFAULT_THRESHOLD,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size: FileSpacePageSize::DEFAULT,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: hdf5_pure::DecodedRelativeAddress::Undefined,
        }),
        manager_addrs: Vec::new(),
    }
    .build()
}

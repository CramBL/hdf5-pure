use std::path::Path;

use hdf5_pure::File;
use hdf5_pure::FileSpaceInfo;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::NUM_FILE_FSM_MANAGERS;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5::plist::file_create::Sizeof;
use rstest::rstest;

use test_util::file_space_info;
use test_util::widths::Widths;
use test_util_hdf5::file_space;
use test_util_hdf5::session;

use super::support::{self, Driver};
use crate::test_util::file_space as oracle_test_util;

// Only HDF5 1.10.0 writes a version 0 message, so the version 0 tests replace the message libhdf5
// writes.
#[rstest]
#[case::all(
    file_space_info::ALL,
    CStrategy::FreeSpaceManager {
        paged: false,
        persist: false,
        threshold: 64,
    },
    FileSpaceStrategy::FsmAggr,
    64
)]
#[case::aggr_vfd(
    file_space_info::AGGR_VFD,
    CStrategy::PageAggregation,
    FileSpaceStrategy::Aggr,
    1
)]
#[case::vfd(file_space_info::VFD, CStrategy::None, FileSpaceStrategy::None, 1)]
fn a_version_0_strategy_reads_as_libhdf5_maps_it(
    #[case] version_0_strategy: u8,
    #[case] c_strategy: CStrategy,
    #[case] strategy: FileSpaceStrategy,
    #[case] threshold: u64,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_version_0.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: false,
                    persist: false,
                    threshold: 64,
                })
            })
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((3,))
            .create("d")
            .unwrap()
            .write(&[1i32, 2, 3])
            .unwrap();
        file.close().unwrap();
    }
    file_space_info::replace_message(
        &path,
        extension_addr(&path),
        &file_space_info::version_0(Widths::EIGHT, version_0_strategy, 64, &[]),
    );

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        c_strategy
    );
    drop(f);
    let f = if streaming {
        File::open(&path).unwrap()
    } else {
        File::from_bytes(std::fs::read(&path).unwrap()).unwrap()
    };
    assert_eq!(
        f.file_space_info().unwrap(),
        Some(version_0_file_space_info(
            strategy,
            false,
            threshold,
            Vec::new()
        ))
    );
    assert_eq!(
        f.file_space_settings().unwrap(),
        Some(file_space::build_settings(strategy, |managed| managed.with_threshold(threshold)))
    );
    assert_eq!(
        f.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

#[rstest]
fn a_version_0_message_s_persisted_free_space_reads_as_libhdf5_reads_it(
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_size: Sizeof,
    #[values(0, 512)] userblock: u64,
) {
    assert_version_0_free_space_reads_as_libhdf5_reads_it(Sizeof::Bytes8, sizeof_size, userblock);
}

// libhdf5 1.10.11 and 1.12.3 bound each address of a version 0 message by `H5_SIZEOF_HADDR_T`, so
// they reject a message whose addresses are narrower (`H5O_fsinfo_decode` in `H5Ofsinfo.c`, HDF5
// 1.10.11, and `H5O__fsinfo_decode`, HDF5 1.12.3).
#[cfg(feature = "__libhdf5-1.14")]
#[rstest]
fn a_version_0_message_s_persisted_free_space_reads_as_libhdf5_reads_it_at_a_narrow_address_width(
    #[values(Sizeof::Bytes2, Sizeof::Bytes4)] sizeof_addr: Sizeof,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] sizeof_size: Sizeof,
) {
    assert_version_0_free_space_reads_as_libhdf5_reads_it(sizeof_addr, sizeof_size, 0);
}

fn assert_version_0_free_space_reads_as_libhdf5_reads_it(
    sizeof_addr: Sizeof,
    sizeof_size: Sizeof,
    userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_persisted_version_0.h5");
    let freed = support::write_c_persisted_with_a_hole(
        &path,
        Driver::Sec2,
        sizeof_addr,
        sizeof_size,
        userblock,
    );
    let undefined =
        RelativeAddress::undefined(OffsetWidth::try_from(sizeof_addr as u8).unwrap()).get();
    let version_1 = rewrite_as_version_0(
        &path,
        Widths::new(sizeof_addr.into(), sizeof_size.into()),
        undefined,
    );

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: false,
            persist: true,
            threshold: 1,
        }
    );
    let free_c = f.free_space();
    drop(f);
    let f = File::from_bytes(std::fs::read(&path).unwrap()).unwrap();
    let (version_0_managers, _) = version_1
        .manager_addrs()
        .split_at(file_space_info::VERSION_0_MANAGERS);
    let settings = Some(FileSpaceSettings::fsm_aggr().with_persistence(true).build());
    assert_eq!(f.file_space_settings().unwrap(), settings);
    let streamed = File::open(&path).unwrap();
    assert_eq!(streamed.file_space_settings().unwrap(), settings);
    assert_eq!(
        streamed.file_space_info().unwrap(),
        f.file_space_info().unwrap()
    );
    assert_eq!(
        f.file_space_info().unwrap(),
        Some(version_0_file_space_info(
            FileSpaceStrategy::FsmAggr,
            true,
            1,
            version_0_managers.to_vec(),
        ))
    );
    let free = support::assert_supported_free_sections(&path);
    assert!(
        free.sections().any(|section| {
            section.address().get() == freed - userblock && section.length().get() == 1600
        }),
        "{free:?}"
    );
    assert_eq!(free.free_bytes(), free_c);
    // `H5FS__cache_sinfo_deserialize` in H5FScache.c, HDF5 2.2.0, asserts on these fixtures
    // when their length width is smaller than eight bytes.
    if sizeof_size == Sizeof::Bytes8 {
        drop(f);
        oracle_test_util::checkpoint(
            &path,
            &format!("version-0-{sizeof_addr:?}-{sizeof_size:?}-base-{userblock}"),
            "persisted",
        );
    }
}

#[test]
fn libhdf5_reads_a_version_0_file_after_an_edit_reuses_its_persisted_free_space() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_persisted_version_0_edited.h5");
    let freed = support::write_c_persisted_with_a_hole(
        &path,
        Driver::Sec2,
        Sizeof::Bytes8,
        Sizeof::Bytes8,
        0,
    );
    rewrite_as_version_0(&path, Widths::EIGHT, u64::MAX);

    {
        let s = session::open_rw(&path).unwrap();
        s.root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&[9; 300]);
            })
            .unwrap();
        s.commit().unwrap();
    }
    let total_ours: u64 = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: false,
            persist: true,
            threshold: 1,
        }
    );
    let d = f.dataset("d").unwrap();
    assert!(
        (freed..freed + 1600).contains(&d.offset().unwrap()),
        "the new dataset's data is in the hole at {freed}, at {:?}",
        d.offset()
    );
    assert_eq!(d.read_raw::<i32>().unwrap(), vec![9; 300]);
    assert_eq!(
        f.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1; 400]
    );
    assert_eq!(
        f.dataset("c").unwrap().read_raw::<i32>().unwrap(),
        vec![3; 400]
    );
    assert_eq!(
        f.dataset("big").unwrap().read_raw::<i32>().unwrap(),
        vec![4; 5000]
    );
    assert_eq!(f.free_space(), total_ours);
}

#[test]
fn libhdf5_reads_a_non_persisting_version_0_file_after_an_edit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_non_persisted_version_0_edited.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: false,
                    persist: false,
                    threshold: 64,
                })
            })
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((3,))
            .create("d")
            .unwrap()
            .write(&[1i32, 2, 3])
            .unwrap();
        file.close().unwrap();
    }
    file_space_info::replace_message(
        &path,
        extension_addr(&path),
        &file_space_info::version_0(Widths::EIGHT, file_space_info::ALL, 64, &[]),
    );

    {
        let s = session::open_rw(&path).unwrap();
        s.root()
            .create_dataset("extra", |b| {
                b.with_data::<i32>(&[10, 20, 30]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: false,
            persist: false,
            threshold: 64,
        }
    );
    assert_eq!(
        f.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        f.dataset("extra").unwrap().read_raw::<i32>().unwrap(),
        vec![10, 20, 30]
    );
}

/// Rewrites the version 1 File Space Info message of the file at `path` as a version 0 message with
/// its first six manager addresses, and returns the version 1 message.
///
/// # Panics
///
/// Panics if any of the six other manager addresses is not `undefined`.
fn rewrite_as_version_0(path: &Path, widths: Widths, undefined: u64) -> FileSpaceInfo {
    let version_1 = File::open(path)
        .unwrap()
        .file_space_info()
        .unwrap()
        .unwrap();
    let (version_0_managers, unused) = version_1
        .manager_addrs()
        .split_at(file_space_info::VERSION_0_MANAGERS);
    assert_eq!(
        unused,
        [hdf5_pure::DecodedRelativeAddress::Undefined;
            NUM_FILE_FSM_MANAGERS - file_space_info::VERSION_0_MANAGERS]
    );
    let v0_raw_managers: Vec<u64> = version_0_managers
        .iter()
        .map(|&m| match m {
            hdf5_pure::DecodedRelativeAddress::Defined(addr) => addr.get(),
            hdf5_pure::DecodedRelativeAddress::Undefined => undefined,
        })
        .collect();
    file_space_info::replace_message(
        path,
        extension_addr(path),
        &file_space_info::version_0(
            widths,
            file_space_info::ALL_PERSIST,
            version_1.threshold(),
            &v0_raw_managers,
        ),
    );
    version_1
}

/// Returns the absolute file position of the superblock extension of the file at `path`.
fn extension_addr(path: &Path) -> u64 {
    let file = File::open(path).unwrap();
    let superblock = file.superblock();
    superblock
        .base_address()
        .resolve(superblock.superblock_extension_address().unwrap())
        .unwrap()
        .get()
}

/// Returns the [`FileSpaceInfo`] expected from parsing a version 0 message.
fn version_0_file_space_info(
    strategy: FileSpaceStrategy,
    persist: bool,
    threshold: u64,
    manager_addrs: Vec<hdf5_pure::DecodedRelativeAddress>,
) -> FileSpaceInfo {
    FileSpaceInfoFields {
        strategy,
        persist,
        threshold,
        version_1: None,
        manager_addrs,
    }
    .build()
}

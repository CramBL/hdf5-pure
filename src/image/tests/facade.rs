use std::error::Error as StdError;
use std::fs::{self, OpenOptions};
use std::io::Error as IoError;
use std::io::ErrorKind;

use hdf5_pure_core::__private::{FileRange, FileSpaceInfoFields};
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private as format;
use hdf5_pure_io::__private as image_io;
use rstest::rstest;
use test_util::disk_log;

use super::super::{
    BorrowedHandle, ByteStore, FileImage, LoggedStore, MirrorImage, OsFile, PersistedHandle,
    SourceOnlyImage,
};
use crate::BaseAddress;
use crate::DecodedStoredAddress;
use crate::FileSpacePageSize;
use crate::FileSpaceStrategy;
use crate::StoredAddress;
use crate::address::{AddressMap, BaseAddressExt, ImageFormat, StoredAddressExt};
use crate::error::{Error, FormatError};
use crate::free_sections::{self, PersistedManagerSet};
use crate::source::Source;

#[rstest]
#[case::actual_short_read(4, 4)]
#[case::known_short_source(0, 4)]
fn handle_acquisition_distinguishes_source_bounds_and_io(
    #[case] recorded_length: u64,
    #[case] read_length: usize,
) {
    let path = test_util::temp::temp_path("source.h5");
    fs::write(&path, []).unwrap();
    let file = OsFile::new(fs::File::open(&path).unwrap());
    let error = Error::from(
        image_io::read_bounded(&file, recorded_length, 0, &mut vec![0; read_length]).unwrap_err(),
    );
    drop(file);
    if recorded_length == 0 {
        let Error::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = error
        else {
            panic!("{error:?}");
        };
        assert_eq!((expected, available), (4, 0));
    } else {
        let cause = error.source().unwrap().downcast_ref::<IoError>().unwrap();
        assert_eq!(cause.kind(), ErrorKind::UnexpectedEof);
    }
}

#[rstest]
#[case::probe(true)]
#[case::manager(false)]
fn opening_sources_preserve_read_failures(
    #[case] probe: bool,
    #[values(0, 4)] recorded_length: u64,
) {
    let path = test_util::temp::temp_path("truncated.h5");
    fs::write(&path, []).unwrap();
    let file = OsFile::new(fs::File::open(&path).unwrap());
    let source = BorrowedHandle::new(&file, recorded_length);
    let error = if probe {
        source.finish(source.read_exact_at(0, 4).map_err(Error::from))
    } else {
        free_sections::PersistedManagerSource::read(
            &PersistedHandle::from_borrowed(&source),
            FileRange::new(PhysicalAddress::new(0), 4).unwrap(),
        )
    }
    .unwrap_err();
    drop(source);
    drop(file);
    if recorded_length == 0 {
        let Error::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = error
        else {
            panic!("{error:?}");
        };
        assert_eq!((expected, available), (4, 0));
    } else {
        let cause = error.source().unwrap().downcast_ref::<IoError>().unwrap();
        assert_eq!(cause.kind(), ErrorKind::UnexpectedEof);
    }
}

#[rstest]
#[case::header(ManagerRead::Header)]
#[case::section_list(ManagerRead::SectionList)]
#[case::unused_capacity(ManagerRead::Allocation)]
fn completed_manager_acquisition_preserves_context_and_io(#[case] read: ManagerRead) {
    let widths = format::FormatWidths::from_sizes(8, 8).unwrap();
    let (actual_len, recorded_len, list) = match read {
        ManagerRead::Header => (0, 1024, None),
        ManagerRead::SectionList => (146, 1024, Some(146)),
        ManagerRead::Allocation => (181, 181, Some(146)),
    };
    let (mut header, sections) = test_util::free_space::raw_manager_eight(64, 146, &[(256, 32)]);
    if matches!(read, ManagerRead::Allocation) {
        header[70..78].copy_from_slice(&128u64.to_le_bytes());
        test_util::checksum::restamp(&mut header, 0, 82);
    }
    let mut bytes = vec![0; 181];
    bytes[64..146].copy_from_slice(&header);
    bytes[146..181].copy_from_slice(&sections);
    bytes.truncate(actual_len);
    let path = test_util::temp::temp_path("acquisition.h5");
    fs::write(&path, bytes).unwrap();
    let file = OsFile::new(fs::File::open(&path).unwrap());
    let source = BorrowedHandle::new(&file, recorded_len);
    let info = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: true,
        threshold: 1,
        page_size: FileSpacePageSize::default(),
        page_end_meta_threshold: 0,
        eoa_pre_fsm: None,
        manager_addrs: vec![DecodedStoredAddress::Defined(StoredAddress::new(64))],
    }
    .build();
    let error = PersistedManagerSet::read(
        &PersistedHandle::from_borrowed(&source),
        ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        1024,
        &info,
    )
    .unwrap_err();
    drop(source);
    drop(file);
    let Error::PersistedFreeSpace {
        manager_slot,
        header_address,
        section_list_address,
        section,
        source: cause,
    } = &error
    else {
        panic!("{error:?}")
    };
    assert_eq!(
        (
            *manager_slot,
            *header_address,
            *section_list_address,
            *section
        ),
        (
            0,
            StoredAddress::new(64),
            list.map(StoredAddress::new),
            None
        )
    );
    if matches!(read, ManagerRead::Allocation) {
        let Error::Format(FormatError::UnexpectedSourceEof {
            expected,
            available,
        }) = **cause
        else {
            panic!("{cause:?}")
        };
        assert_eq!((expected, available), (274, 181));
    } else {
        let io = error
            .source()
            .unwrap()
            .source()
            .unwrap()
            .downcast_ref::<IoError>()
            .unwrap();
        assert_eq!(io.kind(), ErrorKind::UnexpectedEof);
    }
}

/// `SourceOnlyImage` must differ from the mirror in exactly one respect.
#[test]
fn source_only_withholds_the_slice_but_reads_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source_only.bin");
    fs::write(&path, b"abcdef").unwrap();
    let handle = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut only = SourceOnlyImage::new(MirrorImage::new(OsFile::new(handle), b"abcdef".to_vec()));

    assert!(only.as_slice().is_none(), "the slice must be withheld");

    only.write_at(1, b"Z").unwrap();
    only.append(b"gh").unwrap();
    assert_eq!(only.len(), 8);

    let mut buf = [0u8; 8];
    only.read_at(0, &mut buf).unwrap();
    assert_eq!(&buf, b"aZcdefgh");
    drop(only);
}

#[test]
fn logged_store_records_operations_and_injects_faults_over_os_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("logged.bin");
    fs::write(&path, b"abcdef").unwrap();
    let handle = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut store = LoggedStore::new(OsFile::new(handle));

    disk_log::start();
    disk_log::start_read_ranges();
    let mut read_buf = [0u8; 4];
    store.read_exact_at(1, &mut read_buf).unwrap();
    assert_eq!(&read_buf, b"bcde");
    assert_eq!(disk_log::take_read_ranges(), [(1, 4)]);

    store.write_all_at(2, b"ZZ").unwrap();
    store.set_len(5).unwrap();
    store.sync_data().unwrap();
    store.sync_all().unwrap();

    let recording = disk_log::finish();
    assert_eq!(
        recording.operations,
        [
            disk_log::DiskOp::Write {
                offset: 2,
                bytes: b"ZZ".to_vec(),
            },
            disk_log::DiskOp::SetLen(5),
        ]
    );
    assert_eq!(
        recording.events,
        [
            disk_log::IoEvent::Write {
                offset: 2,
                requested: 2,
                written: 2,
                outcome: disk_log::IoOutcome::Succeeded,
                operation: Some(0),
            },
            disk_log::IoEvent::Resize {
                length: 5,
                outcome: disk_log::IoOutcome::Succeeded,
                operation: Some(1),
            },
            disk_log::IoEvent::Synchronize {
                kind: disk_log::Synchronization::Data,
                outcome: disk_log::IoOutcome::Succeeded,
            },
            disk_log::IoEvent::Synchronize {
                kind: disk_log::Synchronization::All,
                outcome: disk_log::IoOutcome::Succeeded,
            },
        ]
    );
    assert_eq!(store.len().unwrap(), 5);

    disk_log::fail_write_after(0, 1);
    let write_err = store.write_all_at(0, b"XY").unwrap_err();
    assert_eq!(write_err.kind(), ErrorKind::Other);
    assert_eq!(write_err.to_string(), "injected disk write failure");

    disk_log::fail_resize_after(0, disk_log::FailurePoint::Before);
    let resize_err = store.set_len(2).unwrap_err();
    assert_eq!(resize_err.kind(), ErrorKind::Other);
    assert_eq!(resize_err.to_string(), "injected disk resize failure");

    disk_log::fail_sync_after(0, disk_log::FailurePoint::Before);
    let sync_err = store.sync_data().unwrap_err();
    assert_eq!(sync_err.kind(), ErrorKind::Other);
    assert_eq!(
        sync_err.to_string(),
        "injected disk synchronization failure"
    );

    disk_log::clear_failures();
    drop(store);
    assert_eq!(fs::read(&path).unwrap(), b"XbZZe");
    directory.close().unwrap();
}

enum ManagerRead {
    Allocation,
    Header,
    SectionList,
}

use std::fs;
use std::io::Cursor;
use std::path::Path;

use hdf5_pure::{
    Error, File, FileAccessProperties, FileBuilder, FileSpaceSettings, FileSpaceStrategy,
    FormatError, MetadataCacheConfig, ReadSeekSource, UserblockSize,
};
use rstest::rstest;
use test_util::file_space_info;
use test_util::object_header::{Message, MessageFlags, MessageType, v1, v2};
use test_util::sohm;
use test_util::superblock::{VERSION_3, v2 as superblock_v2};
use test_util::widths::Widths;

#[rstest]
#[case::open(OpenEntry::Open)]
#[case::open_with_options(OpenEntry::OpenWithOptions)]
#[case::from_bytes(OpenEntry::FromBytes)]
#[case::from_bytes_with_options(OpenEntry::FromBytesWithOptions)]
#[case::from_source(OpenEntry::FromSource)]
#[case::from_source_with_options(OpenEntry::FromSourceWithOptions)]
#[case::open_swmr(OpenEntry::OpenSwmr)]
#[case::open_swmr_with_options(OpenEntry::OpenSwmrWithOptions)]
#[case::open_swmr_writer(OpenEntry::OpenSwmrWriter)]
#[case::open_swmr_writer_with_options(OpenEntry::OpenSwmrWriterWithOptions)]
#[case::open_rw(OpenEntry::OpenRw)]
#[case::open_rw_with_options(OpenEntry::OpenRwWithOptions)]
fn superblock_extension_with_must_understand_cache_image_is_rejected_at_open(
    #[case] entry: OpenEntry,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("metadata-cache-image.h5");
    let extension = v2::Header::new()
        .message(
            Message::new(MessageType::METADATA_CACHE_IMAGE, &[0; 16])
                .with_flags(MessageFlags::FAIL_IF_UNKNOWN_ALWAYS),
        )
        .build();
    let bytes = build_v3_image_with_extension(0, &[], &extension, None);
    fs::write(&path, &bytes).unwrap();

    let err = entry.open(&path, bytes).unwrap_err();
    let Error::Format(FormatError::UnsupportedMessage(kind)) = err else {
        panic!("expected UnsupportedMessage(0x0018), got {err:?}");
    };
    assert_eq!(kind, MessageType::METADATA_CACHE_IMAGE.0);
}

#[rstest]
#[case::bad_extension_signature(ExtensionOpenFault::BadExtensionSignature)]
#[case::bad_extension_checksum(ExtensionOpenFault::BadExtensionChecksum)]
#[case::out_of_range_extension_address(ExtensionOpenFault::OutOfRangeExtensionAddress)]
#[case::overflowing_extension_address(ExtensionOpenFault::OverflowingExtensionAddress)]
#[case::over_limit_continuation_nesting(ExtensionOpenFault::OverLimitContinuationNesting)]
#[case::invalid_sohm_message_version(ExtensionOpenFault::InvalidSohmMessageVersion)]
#[case::invalid_sohm_table_signature(ExtensionOpenFault::InvalidSohmTableSignature)]
#[case::bad_sohm_table_checksum(ExtensionOpenFault::BadSohmTableChecksum)]
fn corrupt_superblock_extension_or_sohm_is_rejected_at_open(
    #[case] fault: ExtensionOpenFault,
    #[values(
        OpenEntry::FromBytes,
        OpenEntry::FromSource,
        OpenEntry::Open,
        OpenEntry::OpenSwmr,
        OpenEntry::OpenRw,
        OpenEntry::OpenSwmrWriter
    )]
    entry: OpenEntry,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("corrupt-extension.h5");
    let (bytes, expected) = build_corrupt_extension_image(fault);
    fs::write(&path, &bytes).unwrap();

    let err = entry.open(&path, bytes).unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({expected:?}), got {err:?}");
    };
    assert_eq!(format_err, expected);
}

#[rstest]
#[case::from_bytes(OpenEntry::FromBytes)]
#[case::from_source(OpenEntry::FromSource)]
#[case::open(OpenEntry::Open)]
#[case::open_swmr(OpenEntry::OpenSwmr)]
fn valid_superblock_extension_with_optional_messages_opens_cleanly(#[case] entry: OpenEntry) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("valid-extension.h5");
    let table = empty_sohm_table();
    let fsinfo_body =
        file_space_info::non_persistent_version_1(Widths::EIGHT, file_space_info::ALL, 1, 4096);
    let base_bytes = base_v3_file(0);
    let table_offset = u64::try_from(base_bytes.len()).unwrap();
    let extension = v2::Header::new()
        .message(Message::new(MessageType::FILE_SPACE_INFO, &fsinfo_body))
        .message(Message::new(
            MessageType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(table_offset, 1, Widths::EIGHT),
        ))
        .message(Message::new(MessageType::BTREE_K_VALUES, &[0xFF; 7]))
        .message(
            Message::new(MessageType::DRIVER_INFO, b"custom-driver-payload")
                .with_flags(MessageFlags::MARK_IF_UNKNOWN),
        )
        .message(
            Message::new(MessageType::METADATA_CACHE_IMAGE, &[0; 16])
                .with_flags(MessageFlags::MARK_IF_UNKNOWN),
        )
        .build();
    let bytes = build_v3_image_with_extension(0, &table, &extension, None);
    fs::write(&path, &bytes).unwrap();

    let file = entry.open(&path, bytes).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    let info = file.file_space_info().unwrap().unwrap();
    assert_eq!(info.strategy(), FileSpaceStrategy::Aggr);
    assert!(!info.persist());
    file.close().unwrap();
}

#[rstest]
#[case::from_bytes(OpenEntry::FromBytes, false)]
#[case::from_source(OpenEntry::FromSource, false)]
#[case::open(OpenEntry::Open, false)]
#[case::open_swmr(OpenEntry::OpenSwmr, false)]
#[case::open_rw(OpenEntry::OpenRw, true)]
fn driver_info_must_understand_flags_follow_access_mode(
    #[case] entry: OpenEntry,
    #[case] writable: bool,
    #[values(false, true)] always: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("driver-info-flags.h5");
    let flags = if always {
        MessageFlags::FAIL_IF_UNKNOWN_ALWAYS
    } else {
        MessageFlags::FAIL_IF_UNKNOWN_AND_OPEN_FOR_WRITE
    };
    let extension = v2::Header::new()
        .message(Message::new(MessageType::DRIVER_INFO, b"driver").with_flags(flags))
        .build();
    let bytes = build_v3_image_with_extension(0, &[], &extension, None);
    fs::write(&path, &bytes).unwrap();

    if always || writable {
        let err = entry.open(&path, bytes).unwrap_err();
        let Error::Format(FormatError::UnsupportedMessage(kind)) = err else {
            panic!("expected UnsupportedMessage(0x0014), got {err:?}");
        };
        assert_eq!(kind, MessageType::DRIVER_INFO.0);
    } else {
        let file = entry.open(&path, bytes).unwrap();
        assert_eq!(
            file.dataset("values").unwrap().read::<i32>().unwrap(),
            [1, 2, 3, 4]
        );
        file.close().unwrap();
    }
}

#[rstest]
#[case::from_bytes(OpenEntry::FromBytes)]
#[case::from_source(OpenEntry::FromSource)]
#[case::open(OpenEntry::Open)]
#[case::open_swmr(OpenEntry::OpenSwmr)]
fn malformed_file_space_info_remains_lazy_on_read_only_open(#[case] entry: OpenEntry) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("lazy-fsinfo.h5");
    let table = empty_sohm_table();
    let base_bytes = base_v3_file(0);
    let table_offset = u64::try_from(base_bytes.len()).unwrap();
    let extension = v2::Header::new()
        .message(Message::new(MessageType::FILE_SPACE_INFO, &[99]))
        .message(Message::new(
            MessageType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(table_offset, 1, Widths::EIGHT),
        ))
        .build();
    let bytes = build_v3_image_with_extension(0, &table, &extension, None);
    fs::write(&path, &bytes).unwrap();

    let file = entry.open(&path, bytes).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    let err = file.file_space_info().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::UnsupportedFileSpaceInfoVersion(99))
        ),
        "{err:?}"
    );
    file.close().unwrap();
}

#[test]
fn malformed_file_space_info_is_rejected_by_open_rw() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("open-rw-fsinfo.h5");
    let table = empty_sohm_table();
    let base_bytes = base_v3_file(0);
    let table_offset = u64::try_from(base_bytes.len()).unwrap();
    let extension = v2::Header::new()
        .message(Message::new(MessageType::FILE_SPACE_INFO, &[99]))
        .message(Message::new(
            MessageType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(table_offset, 1, Widths::EIGHT),
        ))
        .build();
    let bytes = build_v3_image_with_extension(0, &table, &extension, None);
    fs::write(&path, &bytes).unwrap();

    let err = File::open_rw(&path).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::UnsupportedFileSpaceInfoVersion(99))
        ),
        "{err:?}"
    );
}

#[test]
fn swmr_refresh_rejects_must_understand_cache_image_and_preserves_prior_state() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("swmr-refresh-cache-image.h5");
    let valid_bytes = base_v3_file(0);
    fs::write(&path, &valid_bytes).unwrap();

    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File::open_swmr_with_options(&path, properties).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    let before_size = file.file_size();
    let before_superblock = file.superblock().clone();
    let before_stats = file.metadata_cache_stats().unwrap();
    assert!(before_stats.entries() > 0);

    let extension = v2::Header::new()
        .message(
            Message::new(MessageType::METADATA_CACHE_IMAGE, &[0; 16])
                .with_flags(MessageFlags::FAIL_IF_UNKNOWN_ALWAYS),
        )
        .build();
    let invalid_bytes = build_v3_image_with_extension(0, &[], &extension, None);
    fs::write(&path, &invalid_bytes).unwrap();

    let err = file.refresh().unwrap_err();
    let Error::Format(FormatError::UnsupportedMessage(kind)) = err else {
        panic!("expected UnsupportedMessage(0x0018), got {err:?}");
    };
    assert_eq!(kind, MessageType::METADATA_CACHE_IMAGE.0);
    assert_eq!(file.file_size(), before_size);
    assert_eq!(file.superblock(), &before_superblock);
    assert_eq!(file.metadata_cache_stats().unwrap(), before_stats);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    file.close().unwrap();
}

#[derive(Clone, Copy)]
enum OpenEntry {
    FromBytes,
    FromBytesWithOptions,
    FromSource,
    FromSourceWithOptions,
    Open,
    OpenRw,
    OpenRwWithOptions,
    OpenSwmr,
    OpenSwmrWithOptions,
    OpenSwmrWriter,
    OpenSwmrWriterWithOptions,
    OpenWithOptions,
}

impl OpenEntry {
    fn open(self, path: &Path, bytes: Vec<u8>) -> Result<File, Error> {
        let properties = FileAccessProperties::new();
        match self {
            Self::FromBytes => File::from_bytes(bytes),
            Self::FromBytesWithOptions => File::from_bytes_with_options(bytes, properties),
            Self::FromSource => File::from_source(ReadSeekSource::new(Cursor::new(bytes)).unwrap()),
            Self::FromSourceWithOptions => File::from_source_with_options(
                ReadSeekSource::new(Cursor::new(bytes)).unwrap(),
                properties,
            ),
            Self::Open => File::open(path),
            Self::OpenRw => File::open_rw(path),
            Self::OpenRwWithOptions => File::open_rw_with_options(path, properties),
            Self::OpenSwmr => File::open_swmr(path),
            Self::OpenSwmrWithOptions => File::open_swmr_with_options(path, properties),
            Self::OpenSwmrWriter => File::open_swmr_writer(path),
            Self::OpenSwmrWriterWithOptions => {
                File::open_swmr_writer_with_options(path, properties)
            }
            Self::OpenWithOptions => File::open_with_options(path, properties),
        }
    }
}

#[derive(Clone, Copy)]
enum ExtensionOpenFault {
    BadExtensionChecksum,
    BadExtensionSignature,
    BadSohmTableChecksum,
    InvalidSohmMessageVersion,
    InvalidSohmTableSignature,
    OutOfRangeExtensionAddress,
    OverflowingExtensionAddress,
    OverLimitContinuationNesting,
}

fn build_corrupt_extension_image(fault: ExtensionOpenFault) -> (Vec<u8>, FormatError) {
    match fault {
        ExtensionOpenFault::BadExtensionSignature => {
            let mut extension = v2::Header::new().message(Message::nil(8)).build();
            extension[0] = 0;
            (
                build_v3_image_with_extension(0, &[], &extension, None),
                FormatError::InvalidObjectHeaderVersion(0),
            )
        }
        ExtensionOpenFault::BadExtensionChecksum => {
            let mut extension = v2::Header::new().message(Message::nil(8)).build();
            let checksum_at = extension.len() - 4;
            let computed = u32::from_le_bytes(extension[checksum_at..].try_into().unwrap());
            extension[checksum_at] ^= 0xff;
            let expected = u32::from_le_bytes(extension[checksum_at..].try_into().unwrap());
            (
                build_v3_image_with_extension(0, &[], &extension, None),
                FormatError::ChecksumMismatch { expected, computed },
            )
        }
        ExtensionOpenFault::OutOfRangeExtensionAddress => {
            let base = base_v3_file(0);
            let available = u64::try_from(base.len()).unwrap();
            let out_of_range = available + 4_096;
            (
                build_v3_image_with_extension(0, &[], &[], Some(out_of_range)),
                FormatError::UnexpectedSourceEof {
                    expected: out_of_range + 4,
                    available,
                },
            )
        }
        ExtensionOpenFault::OverflowingExtensionAddress => {
            let overflowing = u64::MAX - 100;
            (
                build_v3_image_with_extension(512, &[], &[], Some(overflowing)),
                FormatError::OffsetOverflow {
                    offset: overflowing,
                    length: 512,
                },
            )
        }
        ExtensionOpenFault::OverLimitContinuationNesting => {
            let mut bytes = base_v3_file(0);
            let root = File::from_bytes(bytes.clone())
                .unwrap()
                .superblock()
                .root_group_address()
                .get();
            let mut next = None;
            for _ in 0..33 {
                let mut records = vec![Message::nil(8)];
                if let Some((at, len)) = next {
                    records.push(Message::continuation(at, len, Widths::EIGHT));
                }
                let piece = v1::message_records(&records);
                let at = u64::try_from(bytes.len()).unwrap();
                let len = u64::try_from(piece.len()).unwrap();
                bytes.extend_from_slice(&piece);
                next = Some((at, len));
            }
            let (at, len) = next.unwrap();
            let ext_offset = u64::try_from(bytes.len()).unwrap();
            let ext_root = v1::Header::new()
                .message(Message::continuation(at, len, Widths::EIGHT))
                .build();
            bytes.extend_from_slice(&ext_root);
            let eof = u64::try_from(bytes.len()).unwrap();
            let superblock = superblock_v2::Superblock::new(Widths::EIGHT)
                .version(VERSION_3)
                .base_address(0)
                .extension_address(ext_offset)
                .eof_address(eof)
                .root_header_address(root)
                .build();
            bytes[..superblock.len()].copy_from_slice(&superblock);
            (bytes, FormatError::NestingDepthExceeded)
        }
        ExtensionOpenFault::InvalidSohmMessageVersion => {
            let mut body = sohm::table_message(4_096, 1, Widths::EIGHT);
            body[0] = 99;
            let extension = v2::Header::new()
                .message(Message::new(MessageType::SHARED_MESSAGE_TABLE, &body))
                .build();
            (
                build_v3_image_with_extension(0, &[], &extension, None),
                FormatError::InvalidSohmTableVersion(99),
            )
        }
        ExtensionOpenFault::InvalidSohmTableSignature => {
            let base = base_v3_file(0);
            let table_offset = u64::try_from(base.len()).unwrap();
            let mut table = empty_sohm_table();
            table[0] = 0;
            let extension = v2::Header::new()
                .message(Message::new(
                    MessageType::SHARED_MESSAGE_TABLE,
                    &sohm::table_message(table_offset, 1, Widths::EIGHT),
                ))
                .build();
            (
                build_v3_image_with_extension(0, &table, &extension, None),
                FormatError::InvalidSohmTableSignature,
            )
        }
        ExtensionOpenFault::BadSohmTableChecksum => {
            let base = base_v3_file(0);
            let table_offset = u64::try_from(base.len()).unwrap();
            let mut table = empty_sohm_table();
            let checksum_at = table.len() - 4;
            let computed = u32::from_le_bytes(table[checksum_at..].try_into().unwrap());
            table[checksum_at] ^= 0xff;
            let expected = u32::from_le_bytes(table[checksum_at..].try_into().unwrap());
            let extension = v2::Header::new()
                .message(Message::new(
                    MessageType::SHARED_MESSAGE_TABLE,
                    &sohm::table_message(table_offset, 1, Widths::EIGHT),
                ))
                .build();
            (
                build_v3_image_with_extension(0, &table, &extension, None),
                FormatError::ChecksumMismatch { expected, computed },
            )
        }
    }
}

fn build_v3_image_with_extension(
    userblock: u64,
    table: &[u8],
    extension: &[u8],
    override_extension_address: Option<u64>,
) -> Vec<u8> {
    let mut bytes = base_v3_file(userblock);
    let root = File::from_bytes(bytes.clone())
        .unwrap()
        .superblock()
        .root_group_address()
        .get();
    bytes.extend_from_slice(table);
    let extension_address = override_extension_address
        .unwrap_or_else(|| u64::try_from(bytes.len()).unwrap() - userblock);
    bytes.extend_from_slice(extension);
    let eof = u64::try_from(bytes.len()).unwrap();
    let superblock = superblock_v2::Superblock::new(Widths::EIGHT)
        .version(VERSION_3)
        .base_address(userblock)
        .extension_address(extension_address)
        .eof_address(eof)
        .root_header_address(root)
        .build();
    let superblock_at = usize::try_from(userblock).unwrap();
    bytes[superblock_at..superblock_at + superblock.len()].copy_from_slice(&superblock);
    bytes
}

fn base_v3_file(userblock: u64) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    if userblock != 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    }
    builder
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder.finish().unwrap()
}

fn empty_sohm_table() -> Vec<u8> {
    sohm::table(
        &[sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: 1 << MessageType::DATATYPE.0,
            min_message_size: 8,
            list_max: 4,
            btree_min: 2,
            message_count: 0,
            index_address: None,
            heap_address: None,
        }],
        Widths::EIGHT,
    )
}

use hdf5_pure_core::__private::{SuperblockFields, SuperblockStatus};
use hdf5_pure_core::{
    BaseAddress, DecodedRelativeAddress, EofAddress, FileSpaceStrategy, FormatError, LengthWidth,
    OffsetWidth, PhysicalAddress, RelativeAddress, Superblock,
};
use hdf5_pure_format::__private::{
    AccessMode, FormatWidths, SharedMessageTableMessage, SohmIndexHeader, SohmIndexKind, SohmTable,
};
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
use test_util::file_space_info;
use test_util::object_header::Message;
use test_util::object_header::MessageFlags;
use test_util::object_header::MessageType;
use test_util::object_header::v1;
use test_util::object_header::v2;
use test_util::sohm;
use test_util::widths::Widths;
use test_util_io::NonResidentBytes;

use crate::address::AddressMap;
use crate::address::ImageFormat;
use crate::extension::ExtensionSummary;
use crate::extension::OpeningMetadata;
use crate::extension::SharedTableSummary;
use crate::view::PhysicalView;

#[derive(Clone, Copy)]
enum BodyError {
    FileSpace,
    SharedTable,
}

#[derive(Clone, Copy)]
enum HeaderVersion {
    Legacy,
    Modern,
}

#[rstest]
#[case::v1(None, HeaderVersion::Legacy)]
#[case::v2(None, HeaderVersion::Modern)]
#[case::file_space(Some(BodyError::FileSpace), HeaderVersion::Modern)]
#[case::shared_table(Some(BodyError::SharedTable), HeaderVersion::Modern)]
fn extension_facts_preserve_independent_message_results(
    #[case] error: Option<BodyError>,
    #[case] version: HeaderVersion,
) {
    let mut file_space = file_space_info::version_0(
        Widths::EIGHT,
        file_space_info::ALL_PERSIST,
        7,
        &[u64::MAX; file_space_info::VERSION_0_MANAGERS],
    );
    let mut table = sohm::table_message(8_192, 2, Widths::EIGHT);
    match error {
        Some(BodyError::FileSpace) => file_space[0] = 99,
        Some(BodyError::SharedTable) => table[0] = 99,
        None => {}
    }
    let messages = [
        Message::new(MessageType::FILE_SPACE_INFO, &file_space),
        Message::new(MessageType::SHARED_MESSAGE_TABLE, &table),
        Message::new(MessageType::FILE_SPACE_INFO, &[98]),
        Message::new(MessageType::SHARED_MESSAGE_TABLE, &[98]),
    ];
    let bytes = match version {
        HeaderVersion::Modern => v2::Header::new().messages(messages).build(),
        HeaderVersion::Legacy => v1::Header::new()
            .messages(messages.map(|mut message| {
                message.data.resize(
                    message.data.len().div_ceil(v1::MESSAGE_ALIGNMENT) * v1::MESSAGE_ALIGNMENT,
                    0,
                );
                message
            }))
            .build(),
    };
    let facts = ExtensionSummary::read(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(
                FormatWidths {
                    offsets: OffsetWidth::Eight,
                    lengths: LengthWidth::Eight,
                },
                AddressMap::from_effective_base(BaseAddress::ZERO),
            ),
        ),
        AccessMode::ReadWrite,
        PhysicalAddress::new(0),
        None,
    )
    .unwrap();
    match error {
        Some(BodyError::FileSpace) => assert!(
            matches!(
                facts.file_space,
                Err(FormatError::UnsupportedFileSpaceInfoVersion(99))
            ),
            "{:?}",
            facts.file_space
        ),
        _ => {
            let info = facts.file_space.unwrap().unwrap();
            assert_eq!(info.strategy(), FileSpaceStrategy::FsmAggr);
            assert!(info.persist());
            assert_eq!(info.threshold(), 7);
            assert_eq!(
                info.manager_addrs().len(),
                file_space_info::VERSION_0_MANAGERS
            );
            assert_eq!(
                info.manager_addrs(),
                vec![DecodedRelativeAddress::Undefined; file_space_info::VERSION_0_MANAGERS]
            );
            assert_eq!(info.page_size(), None);
            assert_eq!(info.page_end_meta_threshold(), None);
            assert_eq!(info.eoa_pre_fsm(), None);
        }
    }
    match error {
        Some(BodyError::SharedTable) => assert!(
            matches!(
                facts.shared_table,
                Err(FormatError::InvalidSohmTableVersion(99))
            ),
            "{:?}",
            facts.shared_table
        ),
        _ => {
            let table = facts.shared_table.unwrap().unwrap();
            assert_eq!(table.table_address, RelativeAddress::new(8_192));
            assert_eq!(table.index_count, 2);
        }
    }
}

#[rstest]
#[case::combined(false)]
#[case::shared_table_only(true)]
fn a_later_header_error_precedes_a_pending_message_error(#[case] shared_only: bool) {
    let bytes = v2::Header::new()
        .message(Message::new(MessageType::FILE_SPACE_INFO, &[99]))
        .message(
            Message::new(MessageType::UNKNOWN, &[0xA5])
                .with_flags(MessageFlags::FAIL_IF_UNKNOWN_ALWAYS),
        )
        .build();
    let address = PhysicalAddress::new(0);
    let context = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let view = PhysicalView::with_format(bytes.as_slice(), context);
    let error = if shared_only {
        SharedTableSummary::read(view, AccessMode::ReadWrite, address)
            .err()
            .unwrap()
    } else {
        ExtensionSummary::read(view, AccessMode::ReadWrite, address, None)
            .err()
            .unwrap()
    };
    let FormatError::UnsupportedMessage(kind) = error else {
        panic!("expected UnsupportedMessage, got {error:?}");
    };
    assert_eq!(kind, MessageType::UNKNOWN.0);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn a_shared_table_query_skips_file_space_decoding_and_allocation() {
    let bytes = v2::Header::new()
        .message(Message::new(
            MessageType::FILE_SPACE_INFO,
            &file_space_info::version_0(
                Widths::EIGHT,
                file_space_info::ALL_PERSIST,
                7,
                &[u64::MAX; file_space_info::VERSION_0_MANAGERS],
            ),
        ))
        .message(Message::new(
            MessageType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(8_192, 2, Widths::EIGHT),
        ))
        .message(Message::new(MessageType::SHARED_MESSAGE_TABLE, &[99]))
        .build();
    let address = PhysicalAddress::new(0);
    let context = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let view = PhysicalView::with_format(bytes.as_slice(), context);
    let (selected, measured) = allocation::measure("shared_table_only", || {
        SharedTableSummary::read(view, AccessMode::ReadWrite, address).unwrap()
    });
    let (combined, control) = allocation::measure("shared_table_combined_control", || {
        ExtensionSummary::read(view, AccessMode::ReadWrite, address, None).unwrap()
    });
    let selected = selected.into_message().unwrap().unwrap();
    assert_eq!(selected.table_address, RelativeAddress::new(8_192));
    assert_eq!(selected.index_count, 2);
    assert_eq!(combined.shared_table.unwrap(), Some(selected));
    let info = combined.file_space.unwrap().unwrap();
    assert!(info.persist());
    assert_eq!(info.threshold(), 7);
    assert_eq!(
        info.manager_addrs(),
        vec![DecodedRelativeAddress::Undefined; file_space_info::VERSION_0_MANAGERS]
    );
    assert!(control.blocks > 0, "{control}");
    assert!(
        control.live_bytes >= u64::try_from(file_space_info::VERSION_0_MANAGERS).unwrap(),
        "{control}"
    );
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(measured.live_bytes, 0, "{measured}");
}

#[test]
fn a_shared_table_query_preserves_readable_message_errors() {
    let bytes = v2::Header::new()
        .message(Message::new(MessageType::FILE_SPACE_INFO, &[98]))
        .message(Message::new(MessageType::SHARED_MESSAGE_TABLE, &[99]))
        .build();
    let summary = SharedTableSummary::read(
        PhysicalView::with_format(
            bytes.as_slice(),
            ImageFormat::new(
                FormatWidths {
                    offsets: OffsetWidth::Eight,
                    lengths: LengthWidth::Eight,
                },
                AddressMap::from_effective_base(BaseAddress::ZERO),
            ),
        ),
        AccessMode::ReadWrite,
        PhysicalAddress::new(0),
    )
    .unwrap();
    let error = summary.into_message().unwrap_err();
    assert!(
        matches!(error, FormatError::InvalidSohmTableVersion(99)),
        "{error:?}"
    );
}

#[rstest]
fn opening_metadata_from_message_propagates_message_and_table_errors(
    #[values(false, true)] non_resident: bool,
) {
    let mut table = sohm::table(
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
    );
    table[0] = 0;
    let format = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let message = SharedMessageTableMessage {
        table_address: RelativeAddress::new(0),
        index_count: 1,
    };
    let (message_err, table_err, absent) = if non_resident {
        let reader = NonResidentBytes::new(table.as_slice());
        let view = PhysicalView::with_format(&reader, format);
        (
            OpeningMetadata::from_message(view, Err(FormatError::InvalidSohmTableVersion(99)))
                .unwrap_err(),
            OpeningMetadata::from_message(view, Ok(Some(message))).unwrap_err(),
            OpeningMetadata::from_message(view, Ok(None))
                .unwrap()
                .into_table(),
        )
    } else {
        let view = PhysicalView::with_format(table.as_slice(), format);
        (
            OpeningMetadata::from_message(view, Err(FormatError::InvalidSohmTableVersion(99)))
                .unwrap_err(),
            OpeningMetadata::from_message(view, Ok(Some(message))).unwrap_err(),
            OpeningMetadata::from_message(view, Ok(None))
                .unwrap()
                .into_table(),
        )
    };
    assert_eq!(message_err, FormatError::InvalidSohmTableVersion(99));
    assert_eq!(table_err, FormatError::InvalidSohmTableSignature);
    assert!(absent.is_none());
}

#[rstest]
#[case::absent(OffsetWidth::Eight, None)]
#[case::undefined_eight_byte_offset(
    OffsetWidth::Eight,
    Some(RelativeAddress::undefined(OffsetWidth::Eight))
)]
#[case::undefined_four_byte_offset(
    OffsetWidth::Four,
    Some(RelativeAddress::undefined(OffsetWidth::Four))
)]
fn opening_metadata_read_returns_none_for_absent_or_undefined_extension_address(
    #[case] offset_width: OffsetWidth,
    #[case] extension_address: Option<RelativeAddress>,
) {
    let format = ImageFormat::new(
        FormatWidths {
            offsets: offset_width,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let superblock = superblock_with_extension_address(offset_width, extension_address);
    let metadata = OpeningMetadata::read(
        PhysicalView::with_format(&[][..], format),
        AccessMode::ReadOnly,
        &superblock,
    )
    .unwrap();
    assert_eq!(metadata.into_table(), None);
}

#[rstest]
#[case::resident(ReadSource::Resident)]
#[case::reader(ReadSource::Reader)]
fn opening_metadata_read_returns_shared_message_table_from_defined_extension(
    #[case] source: ReadSource,
) {
    let raw_table = sohm::table(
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
    );
    let header = v2::Header::new()
        .message(Message::new(
            MessageType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(0, 1, Widths::EIGHT),
        ))
        .build();
    let extension_offset = u64::try_from(raw_table.len()).unwrap();
    let image = [raw_table, header].concat();
    let format = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let superblock = superblock_with_extension_address(
        OffsetWidth::Eight,
        Some(RelativeAddress::new(extension_offset)),
    );
    let table = read_opening_metadata(image.as_slice(), format, &superblock, source)
        .unwrap()
        .into_table();
    assert_eq!(
        table.as_deref(),
        Some(&SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: 1 << MessageType::DATATYPE.0,
                min_message_size: 8,
                list_max: 4,
                btree_min: 2,
                message_count: 0,
                kind: SohmIndexKind::List,
                index_address: None,
                heap_address: None,
            }],
        }),
    );
}

#[rstest]
#[case::resident(ReadSource::Resident)]
#[case::reader(ReadSource::Reader)]
fn opening_metadata_read_returns_none_when_defined_extension_omits_shared_message_table(
    #[case] source: ReadSource,
) {
    let image = v2::Header::new()
        .message(Message::new(
            MessageType::FILE_SPACE_INFO,
            &file_space_info::version_0(
                Widths::EIGHT,
                file_space_info::ALL_PERSIST,
                7,
                &[u64::MAX; file_space_info::VERSION_0_MANAGERS],
            ),
        ))
        .build();
    let format = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let superblock =
        superblock_with_extension_address(OffsetWidth::Eight, Some(RelativeAddress::ZERO));
    let table = read_opening_metadata(image.as_slice(), format, &superblock, source)
        .unwrap()
        .into_table();
    assert_eq!(table, None);
}

#[test]
fn opening_metadata_read_propagates_extension_address_overflow() {
    let extension_offset = u64::MAX - 8;
    let effective_base = 16;
    let format = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::new(effective_base)),
    );
    let superblock = superblock_with_extension_address(
        OffsetWidth::Eight,
        Some(RelativeAddress::new(extension_offset)),
    );
    let error = OpeningMetadata::read(
        PhysicalView::with_format(&[][..], format),
        AccessMode::ReadOnly,
        &superblock,
    )
    .unwrap_err();
    assert_eq!(
        error,
        FormatError::OffsetOverflow {
            offset: extension_offset,
            length: effective_base,
        },
    );
}

#[rstest]
#[case::unknown_must_understand_message(ExtensionFailure::UnknownMustUnderstandMessage)]
#[case::invalid_shared_message_table_version(ExtensionFailure::InvalidSharedMessageTableVersion)]
#[case::corrupt_shared_message_table(ExtensionFailure::CorruptSharedMessageTable)]
fn opening_metadata_read_propagates_extension_header_and_table_errors(
    #[case] failure: ExtensionFailure,
    #[values(ReadSource::Resident, ReadSource::Reader)] source: ReadSource,
) {
    let (image, extension_offset, expected) = match failure {
        ExtensionFailure::UnknownMustUnderstandMessage => (
            v2::Header::new()
                .message(
                    Message::new(MessageType::UNKNOWN, &[0xA5])
                        .with_flags(MessageFlags::FAIL_IF_UNKNOWN_ALWAYS),
                )
                .build(),
            0,
            FormatError::UnsupportedMessage(MessageType::UNKNOWN.0),
        ),
        ExtensionFailure::InvalidSharedMessageTableVersion => (
            v2::Header::new()
                .message(Message::new(MessageType::SHARED_MESSAGE_TABLE, &[99]))
                .build(),
            0,
            FormatError::InvalidSohmTableVersion(99),
        ),
        ExtensionFailure::CorruptSharedMessageTable => {
            let mut raw_table = sohm::table(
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
            );
            raw_table[0] = 0;
            let header = v2::Header::new()
                .message(Message::new(
                    MessageType::SHARED_MESSAGE_TABLE,
                    &sohm::table_message(0, 1, Widths::EIGHT),
                ))
                .build();
            let offset = u64::try_from(raw_table.len()).unwrap();
            (
                [raw_table, header].concat(),
                offset,
                FormatError::InvalidSohmTableSignature,
            )
        }
    };
    let format = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let superblock = superblock_with_extension_address(
        OffsetWidth::Eight,
        Some(RelativeAddress::new(extension_offset)),
    );
    let error = read_opening_metadata(image.as_slice(), format, &superblock, source).unwrap_err();
    assert_eq!(error, expected);
}

fn read_opening_metadata(
    bytes: &[u8],
    format: ImageFormat,
    superblock: &Superblock,
    source: ReadSource,
) -> Result<OpeningMetadata, FormatError> {
    match source {
        ReadSource::Reader => {
            let reader = NonResidentBytes::new(bytes);
            OpeningMetadata::read(
                PhysicalView::with_format(&reader, format),
                AccessMode::ReadOnly,
                superblock,
            )
        }
        ReadSource::Resident => OpeningMetadata::read(
            PhysicalView::with_format(bytes, format),
            AccessMode::ReadOnly,
            superblock,
        ),
    }
}

fn superblock_with_extension_address(
    offset_width: OffsetWidth,
    superblock_extension_address: Option<RelativeAddress>,
) -> Superblock {
    SuperblockFields {
        status: if superblock_extension_address.is_some() {
            SuperblockStatus::Two(0)
        } else {
            SuperblockStatus::Zero(0)
        },
        offset_size: offset_width,
        length_size: LengthWidth::Eight,
        base_address: BaseAddress::ZERO,
        eof_address: EofAddress::new(0),
        root_group_address: RelativeAddress::ZERO,
        group_leaf_node_k: None,
        group_internal_node_k: None,
        indexed_storage_internal_node_k: None,
        free_space_address: None,
        driver_info_address: None,
        superblock_extension_address,
        checksum: None,
    }
    .build()
}

#[derive(Clone, Copy)]
enum ExtensionFailure {
    CorruptSharedMessageTable,
    InvalidSharedMessageTableVersion,
    UnknownMustUnderstandMessage,
}

#[derive(Clone, Copy)]
enum ReadSource {
    Reader,
    Resident,
}

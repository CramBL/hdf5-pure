use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::__private::FileSpaceInfoVersion1Fields;
use hdf5_pure_core::FileSpaceInfo;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceStrategy;
use proptest::prelude::*;
use proptest::test_runner::FileFailurePersistence;
use rstest::rstest;
use test_util::bytes as fixture_bytes;
use test_util::file_space_info::VERSION_1_PERSIST_FLAG_OFFSET;

use super::message::{self, NUM_FILE_FSM_MANAGERS, VERSION_0, VERSION_1};
use super::write;
use crate::address::DecodedRelativeAddress;
use crate::address::RelativeAddress;
use crate::codec::{DecodePrefix as _, Encode as _, Parsed};
use crate::error::FormatError;
use crate::width::FormatWidths;
use crate::width::LengthWidth;
use crate::width::OffsetWidth;

#[rstest]
#[case::shorter_than_version_1(&[0x02, 0x00], 2)]
#[case::only_a_version(&[0xFF], 0xFF)]
fn an_unsupported_version_is_reported_whatever_the_length_of_its_body(
    #[case] body: &[u8],
    #[case] version: u8,
) {
    assert_eq!(
        FileSpaceInfo::decode_prefix(body, widths(8, 8)),
        Err(FormatError::UnsupportedFileSpaceInfoVersion(version))
    );
}

#[test]
fn an_empty_body_returns_unexpected_eof_at_the_version_byte() {
    assert_eq!(
        FileSpaceInfo::decode_prefix(&[], widths(8, 8)),
        Err(FormatError::UnexpectedEof {
            expected: 1,
            available: 0,
        })
    );
}

#[rstest]
#[case::all_persist(
    0x01,
    &[619, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX],
    version_0_raw(
        FileSpaceStrategy::FsmAggr,
        true,
        64,
        vec![
            DecodedRelativeAddress::Defined(RelativeAddress::new(619)),
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
        ],
    ),
)]
#[case::all(
    0x02,
    &[],
    version_0_raw(FileSpaceStrategy::FsmAggr, false, 64, Vec::new()),
)]
#[case::aggr_vfd(
    0x03,
    &[],
    version_0_raw(FileSpaceStrategy::Aggr, false, 1, Vec::new()),
)]
#[case::vfd(
    0x04,
    &[],
    version_0_raw(FileSpaceStrategy::None, false, 1, Vec::new()),
)]
fn a_version_0_strategy_parses_without_an_end_of_allocation_address(
    #[case] strategy: u8,
    #[case] manager_addrs: &[u64],
    #[case] expected: FileSpaceInfo,
) {
    let body = [
        vec![0x00, strategy],
        64u64.to_le_bytes().to_vec(),
        manager_addrs
            .iter()
            .flat_map(|addr| addr.to_le_bytes())
            .collect(),
    ]
    .concat();

    assert_eq!(
        FileSpaceInfo::decode_prefix(&body, widths(8, 8)).map(Parsed::into_value),
        Ok(expected)
    );
}

#[test]
fn normalizing_version_0_sets_end_of_allocation_and_twelve_manager_slots() {
    let raw_persistent = version_0_raw(
        FileSpaceStrategy::FsmAggr,
        true,
        64,
        vec![
            DecodedRelativeAddress::Defined(RelativeAddress::new(619)),
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
            DecodedRelativeAddress::Undefined,
        ],
    );
    let normalized =
        message::normalize_file_space_info_to_v1(&raw_persistent, RelativeAddress::new(0x4000));
    assert_eq!(normalized.page_size(), Some(FileSpacePageSize::DEFAULT));
    assert_eq!(normalized.page_end_meta_threshold(), Some(0));
    assert_eq!(
        normalized.eoa_pre_fsm(),
        Some(DecodedRelativeAddress::Defined(RelativeAddress::new(
            0x4000
        )))
    );
    assert_eq!(normalized.manager_addrs().len(), 12);
    assert_eq!(
        normalized.manager_addrs()[0],
        DecodedRelativeAddress::Defined(RelativeAddress::new(619))
    );
    assert!(
        normalized.manager_addrs()[1..]
            .iter()
            .all(|a| *a == DecodedRelativeAddress::Undefined)
    );

    let raw_non_persistent = version_0_raw(FileSpaceStrategy::FsmAggr, false, 64, Vec::new());
    let norm_non_persistent =
        message::normalize_file_space_info_to_v1(&raw_non_persistent, RelativeAddress::new(0x4000));
    assert_eq!(
        norm_non_persistent.page_size(),
        Some(FileSpacePageSize::DEFAULT)
    );
    assert_eq!(norm_non_persistent.page_end_meta_threshold(), Some(0));
    assert_eq!(
        norm_non_persistent.eoa_pre_fsm(),
        Some(DecodedRelativeAddress::Undefined)
    );
    assert!(norm_non_persistent.manager_addrs().is_empty());
}

#[test]
fn a_version_0_message_is_read_at_the_widths_of_its_file() {
    // A 4-byte threshold of 64, then 2-byte manager addresses: 0x0841 and five undefined.
    let body = [
        0x00, 0x01, 0x40, 0x00, 0x00, 0x00, 0x41, 0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF,
    ];

    assert_eq!(
        FileSpaceInfo::decode_prefix(&body, widths(2, 4)).map(Parsed::into_value),
        Ok(FileSpaceInfoFields {
            strategy: FileSpaceStrategy::FsmAggr,
            persist: true,
            threshold: 64,
            version_1: None,
            manager_addrs: vec![
                DecodedRelativeAddress::Defined(RelativeAddress::new(0x0841)),
                DecodedRelativeAddress::Undefined,
                DecodedRelativeAddress::Undefined,
                DecodedRelativeAddress::Undefined,
                DecodedRelativeAddress::Undefined,
                DecodedRelativeAddress::Undefined,
            ],
        }
        .build())
    );
}

#[test]
fn the_bytes_after_a_version_0_message_s_fields_are_ignored() {
    let body = [
        0x00, 0x02, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];

    assert_eq!(
        FileSpaceInfo::decode_prefix(&body, widths(8, 8)).map(Parsed::into_value),
        Ok(version_0_raw(
            FileSpaceStrategy::FsmAggr,
            false,
            64,
            Vec::new()
        ))
    );
}

#[rstest]
#[case::only_a_version(vec![0x00], 10)]
#[case::inside_the_threshold(vec![0x00, 0x02, 0x40, 0x00, 0x00], 10)]
#[case::inside_the_manager_addresses([vec![0x00, 0x01], vec![0x40; 8], vec![0xFF; 45]].concat(), 58)]
fn a_version_0_message_that_ends_inside_its_fields_returns_unexpected_eof(
    #[case] body: Vec<u8>,
    #[case] expected: usize,
) {
    assert_eq!(
        FileSpaceInfo::decode_prefix(&body, widths(8, 8)).map(Parsed::into_value),
        Err(FormatError::UnexpectedEof {
            expected,
            available: body.len(),
        })
    );
}

#[rstest]
#[case::default(0x00)]
#[case::past_vfd(0x05)]
fn a_version_0_message_with_an_undefined_strategy_returns_an_error(#[case] strategy: u8) {
    let body = [[0x00, strategy].as_slice(), &64u64.to_le_bytes()].concat();

    assert_eq!(
        FileSpaceInfo::decode_prefix(&body, widths(8, 8)).map(Parsed::into_value),
        Err(FormatError::InvalidFileSpaceStrategy(strategy))
    );
}

#[test]
fn rejects_bad_strategy_code() {
    let mut bytes =
        write::FileSpaceInfo::new(widths(8, 8), &non_persistent(FileSpaceStrategy::None))
            .unwrap()
            .to_bytes()
            .unwrap();
    bytes[1] = 4;
    assert_eq!(
        FileSpaceInfo::decode_prefix(&bytes, widths(8, 8)),
        Err(FormatError::InvalidFileSpaceStrategy(4))
    );
}

#[rstest]
#[case::minimum(512)]
#[case::maximum(1 << 30)]
fn a_page_size_at_a_bound_round_trips(#[case] page_size: u64) {
    let mut fields = FileSpaceInfoFields::from(non_persistent(FileSpaceStrategy::FsmAggr));
    fields.version_1.as_mut().unwrap().page_size = FileSpacePageSize::try_from(page_size).unwrap();
    let info = fields.build();

    let bytes = write::FileSpaceInfo::new(widths(8, 8), &info)
        .unwrap()
        .to_bytes()
        .unwrap();

    assert_eq!(
        (
            bytes[11..19].to_vec(),
            FileSpaceInfo::decode_prefix(&bytes, widths(8, 8)).map(Parsed::into_value)
        ),
        (page_size.to_le_bytes().to_vec(), Ok(info))
    );
}

#[rstest]
#[case::zero(0)]
#[case::below_the_minimum(511)]
#[case::above_the_maximum((1 << 30) + 1)]
#[case::two_gib(2 << 30)]
fn a_page_size_outside_512_bytes_to_1_gib_fails_the_parse(#[case] page_size: u64) {
    let mut bytes =
        write::FileSpaceInfo::new(widths(8, 8), &non_persistent(FileSpaceStrategy::FsmAggr))
            .unwrap()
            .to_bytes()
            .unwrap();
    bytes[11..19].copy_from_slice(&page_size.to_le_bytes());

    assert_eq!(
        FileSpaceInfo::decode_prefix(&bytes, widths(8, 8)),
        Err(FormatError::InvalidFileSpacePageSize(page_size))
    );
}

#[test]
fn a_body_with_fewer_than_twelve_managers_returns_unexpected_eof() {
    let info = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: true,
        threshold: 1,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size: FileSpacePageSize::DEFAULT,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Undefined,
        }),
        manager_addrs: vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
    }
    .build();
    let mut bytes = write::FileSpaceInfo::new(widths(8, 8), &info)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes.truncate(bytes.len() - 8);
    assert_eq!(
        FileSpaceInfo::decode_prefix(&bytes, widths(8, 8)),
        Err(FormatError::UnexpectedEof {
            expected: 125,
            available: 117,
        })
    );
}

#[rstest]
#[case::two(2)]
#[case::four(4)]
#[case::eight(8)]
fn the_undefined_end_of_allocation_is_all_ones_at_the_offset_width(#[case] offset_size: u8) {
    let bytes = write::FileSpaceInfo::new(
        widths(offset_size, 8),
        &non_persistent(FileSpaceStrategy::FsmAggr),
    )
    .unwrap()
    .to_bytes()
    .unwrap();

    assert_eq!(bytes[3 + 8 + 8 + 2..], vec![0xFF; usize::from(offset_size)]);
}

#[rstest]
#[case::end_of_allocation(
    |fields: &mut FileSpaceInfoFields| fields.version_1.as_mut().unwrap().eoa_pre_fsm = DecodedRelativeAddress::Defined(RelativeAddress::new(0x1_0000_0000)),
    FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 },
)]
#[case::manager_address(
    |fields: &mut FileSpaceInfoFields| fields.manager_addrs[1] = DecodedRelativeAddress::Defined(RelativeAddress::new(0x1_0000_0000)),
    FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 },
)]
#[case::page_size(
    |fields: &mut FileSpaceInfoFields| fields.version_1.as_mut().unwrap().page_size = FileSpacePageSize::try_from(0x1_0000).unwrap(),
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 },
)]
fn a_value_wider_than_its_field_returns_an_error(
    #[case] widen: fn(&mut FileSpaceInfoFields),
    #[case] expected: FormatError,
) {
    let mut fields = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: true,
        threshold: 1,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size: FileSpacePageSize::DEFAULT,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Defined(RelativeAddress::new(0x2000)),
        }),
        manager_addrs: vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
    };
    widen(&mut fields);
    let info = fields.build();

    assert_eq!(
        write::FileSpaceInfo::new(widths(4, 2), &info),
        Err(expected)
    );
}

#[test]
fn serializing_unnormalized_version_0_returns_unsupported_version() {
    let info = version_0_raw(FileSpaceStrategy::FsmAggr, false, 1, Vec::new());
    assert_eq!(
        write::FileSpaceInfo::new(widths(8, 8), &info),
        Err(FormatError::UnsupportedFileSpaceInfoVersion(0))
    );
}

#[rstest]
#[case::two_eoa(OffsetWidth::Two, true, 0xFFFF)]
#[case::two_manager(OffsetWidth::Two, false, 0xFFFF)]
#[case::four_eoa(OffsetWidth::Four, true, 0xFFFF_FFFF)]
#[case::four_manager(OffsetWidth::Four, false, 0xFFFF_FFFF)]
#[case::eight_eoa(OffsetWidth::Eight, true, u64::MAX)]
#[case::eight_manager(OffsetWidth::Eight, false, u64::MAX)]
fn serializing_file_space_info_with_defined_sentinel_collision_fails(
    #[case] offset_width: OffsetWidth,
    #[case] in_eoa: bool,
    #[case] sentinel: u64,
) {
    let mut fields = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: true,
        threshold: 1,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size: FileSpacePageSize::DEFAULT,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Undefined,
        }),
        manager_addrs: vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
    };

    if in_eoa {
        fields.version_1.as_mut().unwrap().eoa_pre_fsm =
            DecodedRelativeAddress::Defined(RelativeAddress::new(sentinel));
    } else {
        fields.manager_addrs[0] = DecodedRelativeAddress::Defined(RelativeAddress::new(sentinel));
    }
    let info = fields.build();

    let widths = FormatWidths {
        offsets: offset_width,
        lengths: LengthWidth::Eight,
    };

    assert_eq!(
        write::FileSpaceInfo::new(widths, &info),
        Err(FormatError::DefinedAddressIsUndefined {
            address: sentinel,
            offset_size: offset_width.get(),
        })
    );
}

#[rstest]
fn version_1_fields_preserve_independent_widths_and_unaligned_suffixes(
    #[values(2, 4, 8)] offset_size: u8,
    #[values(2, 4, 8)] length_size: u8,
    #[values(false, true)] persist: bool,
) {
    let widths = widths(offset_size, length_size);
    let fixture_widths =
        test_util::widths::Widths::new(usize::from(offset_size), usize::from(length_size));
    let mut body =
        test_util::file_space_info::non_persistent_version_1(fixture_widths, 3, 0x1234, 513);
    body[VERSION_1_PERSIST_FLAG_OFFSET] = if persist { 0x80 } else { 0 };
    let fixed = body.len();
    let eoa = fixed - usize::from(offset_size);
    body[eoa..].fill(0);
    body[fixed - usize::from(offset_size)] = 0x42;
    body[eoa - 2..eoa].copy_from_slice(&[0xcd, 0xab]);
    let managers = if persist {
        let mut managers = vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS];
        managers[0] = DecodedRelativeAddress::Defined(RelativeAddress::new(0x0841));
        managers[2] = DecodedRelativeAddress::Defined(RelativeAddress::new(0x1806));
        for address in &managers {
            fixture_bytes::push_address(
                &mut body,
                address_bits(*address),
                usize::from(offset_size),
            );
        }
        managers
    } else {
        Vec::new()
    };
    let expected = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::None,
        persist,
        threshold: 0x1234,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size: FileSpacePageSize::try_from(513).unwrap(),
            page_end_meta_threshold: 0xabcd,
            eoa_pre_fsm: DecodedRelativeAddress::Defined(RelativeAddress::new(0x42)),
        }),
        manager_addrs: managers,
    }
    .build();
    let mut unaligned = Aligned([0xbb; 136]);
    unaligned.0[1..1 + body.len()].copy_from_slice(&body);
    assert_eq!(unaligned.0[1..].as_ptr().addr() % 8, 1);
    assert_eq!(
        FileSpaceInfo::decode_prefix(&unaligned.0[1..body.len() + 3], widths)
            .map(Parsed::into_value),
        Ok(expected.clone())
    );
    body[VERSION_1_PERSIST_FLAG_OFFSET] = u8::from(persist);
    if offset_size == 4 && length_size == 2 && persist {
        assert_eq!(
            &body[..25],
            &[
                1, 3, 1, 0x34, 0x12, 1, 2, 0xcd, 0xab, 0x42, 0, 0, 0, 0x41, 8, 0, 0, 0xff, 0xff,
                0xff, 0xff, 6, 0x18, 0, 0,
            ]
        );
    }
    assert_eq!(
        write::FileSpaceInfo::new(widths, &expected).and_then(|encoded| encoded.to_bytes()),
        Ok(body)
    );
}

#[rstest]
fn version_1_prefix_truncation_reports_complete_extent(
    #[values(2, 4, 8)] offset_size: u8,
    #[values(2, 4, 8)] length_size: u8,
) {
    let body = test_util::file_space_info::non_persistent_version_1(
        test_util::widths::Widths::new(usize::from(offset_size), usize::from(length_size)),
        0xff,
        1,
        511,
    );
    for available in 1..body.len() {
        assert_eq!(
            FileSpaceInfo::decode_prefix(&body[..available], widths(offset_size, length_size)),
            Err(FormatError::UnexpectedEof {
                expected: body.len(),
                available
            }),
        );
    }
}

#[rstest]
#[case::version_0(VERSION_0, 6)]
#[case::version_1(VERSION_1, 12)]
fn file_space_info_parsers_report_manager_list_eof_from_the_body_start(
    #[case] version: u8,
    #[case] count: usize,
    #[values(2, 4, 8)] offset_size: u8,
    #[values(2, 4, 8)] length_size: u8,
) {
    let fixture_widths =
        test_util::widths::Widths::new(usize::from(offset_size), usize::from(length_size));
    let mut body = if version == VERSION_0 {
        test_util::file_space_info::version_0(
            fixture_widths,
            test_util::file_space_info::ALL_PERSIST,
            0x1234,
            &[],
        )
    } else {
        let mut body = test_util::file_space_info::non_persistent_version_1(
            fixture_widths,
            test_util::file_space_info::PAGE,
            0x1234,
            513,
        );
        body[VERSION_1_PERSIST_FLAG_OFFSET] = 0x80;
        body
    };
    let prefix_len = body.len();
    for index in 0..count {
        fixture_bytes::push_uint(&mut body, index as u64, usize::from(offset_size));
    }
    let mut expected_fields = if version == VERSION_0 {
        FileSpaceInfoFields::from(version_0_raw(
            FileSpaceStrategy::FsmAggr,
            true,
            0x1234,
            Vec::new(),
        ))
    } else {
        let mut fields = FileSpaceInfoFields::from(non_persistent(FileSpaceStrategy::Page));
        fields.persist = true;
        fields.threshold = 0x1234;
        fields.version_1.as_mut().unwrap().page_size = FileSpacePageSize::try_from(513).unwrap();
        fields
    };
    expected_fields.manager_addrs = (0..count)
        .map(|index| DecodedRelativeAddress::Defined(RelativeAddress::new(index as u64)))
        .collect();
    let expected = expected_fields.build();
    let widths = widths(offset_size, length_size);
    let complete_len = body.len();
    body.extend_from_slice(&[0xf6, 0x17]);
    assert_eq!(
        FileSpaceInfo::decode_prefix(&body, widths).map(Parsed::into_value),
        Ok(expected)
    );
    for available in prefix_len..complete_len {
        let input = &body[..available];
        let error = FormatError::UnexpectedEof {
            expected: complete_len,
            available,
        };
        assert_eq!(FileSpaceInfo::decode_prefix(input, widths), Err(error));
    }
}

#[rstest]
#[case::strategy(0xff, 511, FormatError::InvalidFileSpaceStrategy(0xff))]
#[case::page_size(0, 511, FormatError::InvalidFileSpacePageSize(511))]
fn version_1_prefix_errors_precede_missing_manager_bytes(
    #[case] strategy: u8,
    #[case] page_size: u64,
    #[case] expected: FormatError,
) {
    let mut body = test_util::file_space_info::non_persistent_version_1(
        test_util::widths::Widths::EIGHT,
        strategy,
        1,
        page_size,
    );
    body[VERSION_1_PERSIST_FLAG_OFFSET] = 0xff;
    assert_eq!(
        FileSpaceInfo::decode_prefix(&body, widths(8, 8)),
        Err(expected)
    );
}

#[rstest]
#[case::eight_eight(8, 8, 125, 29)]
#[case::four_two(4, 2, 61, 13)]
fn file_space_info_parsers_report_manager_list_eof_from_the_supplied_subslice(
    #[case] offset_size: u8,
    #[case] length_size: u8,
    #[case] expected: usize,
    #[case] available: usize,
) {
    let fixture_widths =
        test_util::widths::Widths::new(usize::from(offset_size), usize::from(length_size));
    let mut body = test_util::file_space_info::non_persistent_version_1(
        fixture_widths,
        test_util::file_space_info::PAGE,
        1,
        512,
    );
    body[VERSION_1_PERSIST_FLAG_OFFSET] = 0xff;
    let mut enclosing = vec![0xa5; 7];
    enclosing.extend_from_slice(&body);
    enclosing.extend_from_slice(&[0x5a; 3]);
    let input = &enclosing[7..7 + body.len()];
    assert_eq!(input.len(), available);
    let widths = widths(offset_size, length_size);
    let error = FormatError::UnexpectedEof {
        expected,
        available,
    };
    assert_eq!(FileSpaceInfo::decode_prefix(input, widths), Err(error));
}

#[rstest]
#[case::version(|fields: &mut FileSpaceInfoFields| {
    fields.version_1 = None;
    fields.manager_addrs.clear();
    fields.threshold = u64::MAX;
}, FormatError::UnsupportedFileSpaceInfoVersion(0))]
#[case::manager_count(|fields: &mut FileSpaceInfoFields| {
    fields.manager_addrs.clear();
    fields.threshold = u64::MAX;
}, FormatError::InvalidFreeSpaceManager(
    "a persisting version 1 message requires 12 manager addresses, but 0 were provided".into()
))]
#[case::excess_manager_count(|fields: &mut FileSpaceInfoFields| {
    fields.manager_addrs.push(DecodedRelativeAddress::Undefined);
    fields.threshold = u64::MAX;
}, FormatError::InvalidFreeSpaceManager(
    "a persisting version 1 message requires 12 manager addresses, but 13 were provided".into()
))]
#[case::threshold(|fields: &mut FileSpaceInfoFields| {
    fields.threshold = u64::MAX;
    fields.version_1.as_mut().unwrap().page_size = FileSpacePageSize::MAX;
    fields.version_1.as_mut().unwrap().eoa_pre_fsm = DecodedRelativeAddress::Defined(RelativeAddress::new(u64::MAX));
}, FormatError::LengthTooLarge { length: u64::MAX, length_size: 2 })]
#[case::page_size(|fields: &mut FileSpaceInfoFields| {
    fields.version_1.as_mut().unwrap().page_size = FileSpacePageSize::MAX;
    fields.version_1.as_mut().unwrap().eoa_pre_fsm = DecodedRelativeAddress::Defined(RelativeAddress::new(u64::MAX));
}, FormatError::LengthTooLarge { length: 1 << 30, length_size: 2 })]
#[case::end_of_allocation(|fields: &mut FileSpaceInfoFields| {
    fields.version_1.as_mut().unwrap().eoa_pre_fsm = DecodedRelativeAddress::Defined(RelativeAddress::new(0xffff));
    fields.manager_addrs[0] = DecodedRelativeAddress::Defined(RelativeAddress::new(u64::MAX));
}, FormatError::DefinedAddressIsUndefined { address: 0xffff, offset_size: 2 })]
fn version_1_writer_preserves_error_precedence(
    #[case] change: fn(&mut FileSpaceInfoFields),
    #[case] expected: FormatError,
) {
    let mut fields = FileSpaceInfoFields::from(non_persistent(FileSpaceStrategy::Aggr));
    fields.persist = true;
    fields.manager_addrs = vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS];
    change(&mut fields);
    let info = fields.build();
    assert_eq!(
        write::FileSpaceInfo::new(widths(2, 2), &info),
        Err(expected)
    );
}

#[test]
fn nonpersistent_version_1_ignores_unused_manager_addresses() {
    let mut fields = FileSpaceInfoFields::from(non_persistent(FileSpaceStrategy::None));
    fields.manager_addrs = vec![DecodedRelativeAddress::Defined(RelativeAddress::new(
        u64::MAX,
    ))];
    let info = fields.build();
    let expected = test_util::file_space_info::non_persistent_version_1(
        test_util::widths::Widths::new(2, 2),
        3,
        1,
        4096,
    );
    assert_eq!(
        write::FileSpaceInfo::new(widths(2, 2), &info).and_then(|encoded| encoded.to_bytes()),
        Ok(expected)
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 128,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(
            env!("CARGO_MANIFEST_DIR"), "/tests/proptest-regressions/file_space_info.txt"
        )))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn version_1_values_match_independent_bytes(
        (widths, info) in version_1_values(),
        prefix in proptest::collection::vec(any::<u8>(), 0..16),
        suffix in proptest::collection::vec(any::<u8>(), 0..16),
    ) {
        let expected = reference_version_1(widths, &info);
        prop_assert_eq!(
            &write::FileSpaceInfo::new(widths, &info)
                .unwrap()
                .to_bytes()
                .unwrap(),
            &expected
        );
        let input = [prefix.as_slice(), expected.as_slice(), suffix.as_slice()].concat();
        prop_assert_eq!(
            FileSpaceInfo::decode_prefix(&input[prefix.len()..], widths)
                .unwrap()
                .into_value(),
            info
        );
    }


}

fn version_1_values() -> impl Strategy<Value = (FormatWidths, FileSpaceInfo)> {
    (
        proptest::sample::select(vec![
            OffsetWidth::Two,
            OffsetWidth::Four,
            OffsetWidth::Eight,
        ]),
        proptest::sample::select(vec![
            LengthWidth::Two,
            LengthWidth::Four,
            LengthWidth::Eight,
        ]),
    )
        .prop_flat_map(|(offsets, lengths)| {
            let maximum_address = match offsets {
                OffsetWidth::Two => u64::from(u16::MAX),
                OffsetWidth::Four => u64::from(u32::MAX),
                OffsetWidth::Eight => u64::MAX,
            };
            let maximum_length = match lengths {
                LengthWidth::Two => u64::from(u16::MAX),
                LengthWidth::Four => u64::from(u32::MAX),
                LengthWidth::Eight => u64::MAX,
            };
            let maximum_page = maximum_length.min(1 << 30);
            let address = prop_oneof![
                Just(DecodedRelativeAddress::Undefined),
                Just(DecodedRelativeAddress::Defined(RelativeAddress::new(0))),
                Just(DecodedRelativeAddress::Defined(RelativeAddress::new(
                    maximum_address - 1
                ))),
                (0..maximum_address)
                    .prop_map(|value| DecodedRelativeAddress::Defined(RelativeAddress::new(value))),
            ];
            (
                proptest::sample::select(vec![
                    FileSpaceStrategy::FsmAggr,
                    FileSpaceStrategy::Page,
                    FileSpaceStrategy::Aggr,
                    FileSpaceStrategy::None,
                ]),
                any::<bool>(),
                prop_oneof![Just(0), Just(maximum_length), 0..=maximum_length],
                prop_oneof![Just(512), Just(513), Just(maximum_page), 512..=maximum_page],
                1u16..=u16::MAX,
                address.clone(),
                proptest::array::uniform12(address),
            )
                .prop_map(
                    move |(
                        strategy,
                        persist,
                        threshold,
                        page_size,
                        page_end_meta_threshold,
                        eoa,
                        managers,
                    )| {
                        (
                            FormatWidths { offsets, lengths },
                            FileSpaceInfoFields {
                                strategy,
                                persist,
                                threshold,
                                version_1: Some(FileSpaceInfoVersion1Fields {
                                    page_size: FileSpacePageSize::try_from(page_size).unwrap(),
                                    page_end_meta_threshold,
                                    eoa_pre_fsm: eoa,
                                }),
                                manager_addrs: if persist {
                                    managers.to_vec()
                                } else {
                                    Vec::new()
                                },
                            }
                            .build(),
                        )
                    },
                )
        })
}

fn reference_version_1(
    FormatWidths { offsets, lengths }: FormatWidths,
    info: &FileSpaceInfo,
) -> Vec<u8> {
    let strategy = match info.strategy() {
        FileSpaceStrategy::FsmAggr => 0,
        FileSpaceStrategy::Page => 1,
        FileSpaceStrategy::Aggr => 2,
        FileSpaceStrategy::None => 3,
    };
    let mut bytes = vec![1, strategy, u8::from(info.persist())];
    fixture_bytes::push_uint(&mut bytes, info.threshold(), usize::from(lengths.get()));
    fixture_bytes::push_uint(
        &mut bytes,
        info.page_size().unwrap().get(),
        usize::from(lengths.get()),
    );
    bytes.extend_from_slice(&info.page_end_meta_threshold().unwrap().to_le_bytes());
    fixture_bytes::push_address(
        &mut bytes,
        address_bits(info.eoa_pre_fsm().unwrap()),
        usize::from(offsets.get()),
    );
    if info.persist() {
        for address in info.manager_addrs() {
            fixture_bytes::push_address(
                &mut bytes,
                address_bits(*address),
                usize::from(offsets.get()),
            );
        }
    }
    bytes
}

fn address_bits(address: DecodedRelativeAddress) -> Option<u64> {
    match address {
        DecodedRelativeAddress::Defined(address) => Some(address.get()),
        DecodedRelativeAddress::Undefined => None,
    }
}

#[repr(align(8))]
struct Aligned([u8; 136]);

fn widths(offset_size: u8, length_size: u8) -> FormatWidths {
    FormatWidths::from_sizes(offset_size, length_size).unwrap()
}

fn version_0_raw(
    strategy: FileSpaceStrategy,
    persist: bool,
    threshold: u64,
    manager_addrs: Vec<DecodedRelativeAddress>,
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

fn non_persistent(strategy: FileSpaceStrategy) -> FileSpaceInfo {
    FileSpaceInfoFields {
        strategy,
        persist: false,
        threshold: 1,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size: FileSpacePageSize::DEFAULT,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Undefined,
        }),
        manager_addrs: Vec::new(),
    }
    .build()
}
